"""opencode (https://opencode.ai), version 2: the provider entry for this launcher, and opening it in a folder.

opencode reads its providers from ~/.config/opencode/opencode.json. `provider_entry` describes the
launcher as an OpenAI-compatible provider whose models are the registered models; `install` merges
that entry into the user's file and leaves every other key as it was. Choosing one of these models
in opencode makes the launcher load it (httpd.App.ensure_model). opencode 2 still reads this entry,
written in opencode 1's form, and turns it into its own in memory.

Every opencode 2 client talks to a server, by default one background server shared by all of the
user's clients, which keeps the environment and configuration of the client that started it. So
`launch` starts the terminal interface with --standalone, a server of its own started from the
launcher's environment, in a new window of a terminal emulator, in the folder the Control Center's
folder chooser (`folders`) picked. opencode 2 has no --model: the chosen model is the "model" of the
configuration in OPENCODE_CONFIG_CONTENT. opencode 1 has neither --standalone nor this server, and
opencode 2 makes sign-in links from 2.0.17 on, so `check_version` turns away anything older
(`opencode --version` prints "opencode v2..." from version 2 on, a bare number before).

`Remote` is opencode's graphical interface: opencode's own server (`opencode serve`, a web page and
an API) in a folder, with a password made for that run. The page loads without the password and
shows a connection form; the API asks for user "opencode" and the password (HTTP basic
authentication). `Remote.link` asks the server for a link that signs a browser in: it works once,
for 5 minutes, and leaves a cookie that lasts as long as the run's password. The page lists every
project of the user, so `Remote.start` makes a session in the folder, which the page shows first.
It is reachable from this computer only, or also from the local network, or through a cloudflared
quick tunnel. Whoever has the password, or opens a link first, can run commands on this computer
through the agent, so nothing is reachable without them and the tunnel exists only while the run
does.
"""
from __future__ import annotations

import atexit
import base64
import contextlib
import http.client
import json
import os
import posixpath
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config as config_module

PROVIDER = "firemine"
SCHEMA = "https://opencode.ai/config.json"
KEY_VARIABLE = "FIREMINE_API_KEY"
DEFAULT_CONTEXT = 32768
MAX_OUTPUT = 8192
RECENT_FOLDERS = 8
VERSION = re.compile(r"opencode v(\d+)\.(\d+)\.(\d+)")  # what `opencode --version` prints from opencode 2 on
MINIMUM = (2, 0, 17)  # the first opencode with sign-in links (POST /api/pair, /auth/connect)
# The same in sh, for the other computer: 2.0.0 to 2.0.16, or opencode 1's bare number, are too old
TOO_OLD = '"opencode v2.0."[0-9]|"opencode v2.0.1"[0-6]) too_old ;; "opencode v"[0-9]*) ;; *) too_old ;;'
SERVER_USER = "opencode"  # the only user opencode's server accepts
SESSION_MARK = {"firemine": "web"}  # the metadata of the sessions `Remote.start` makes
REMOTE_ACCESS = ("local", "lan", "public")
TUNNEL_ADDRESS = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
TUNNEL_CONNECTED = "Registered tunnel connection"  # cloudflared's line once the tunnel is up
NAME_SERVICE = "https://cloudflare-dns.com/dns-query?type=A&name="  # asked over HTTPS: see `resolves`
# Terminal emulators and the arguments each wants before the command it runs, tried in this order.
TERMINALS = (("xdg-terminal-exec", ()), ("cosmic-term", ("-e",)), ("ptyxis", ("--",)), ("gnome-terminal", ("--",)),
             ("konsole", ("-e",)), ("kitty", ()), ("alacritty", ("-e",)), ("foot", ()), ("wezterm", ("start", "--")),
             ("xfce4-terminal", ("-x",)), ("xterm", ("-e",)))
# A terminal that hands the command to a running instance keeps the launcher's folder: the command changes to its own.
IN_FOLDER = 'cd -- "$1" && shift && exec "$@"'
# The same for a command whose failure has to be read (an ssh that could not log in): the window waits for Enter.
IN_FOLDER_KEEP = ('cd -- "$1" && shift && "$@"; code=$?; [ "$code" -eq 0 ] && exit 0; echo; '
                  'echo "The command ended with code $code. Press Enter to close this window."; read _')
# user@host, host, or a Host of ~/.ssh/config: nothing ssh could read as an option or split
SSH_TARGET = re.compile(r"(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9._-]*")
# opencode 2's installer: the one at https://opencode.ai/install installs opencode 1
INSTALLER = "https://opencode.ai/v2/install"
# What runs on the other computer, by sh whatever its login shell is: opencode in folder $1 with configuration $2, on a
# server of its own (see `launch`). No backslash in it: fish reads one differently inside quotes.
ON_THE_OTHER_COMPUTER = """folder=$1; config=$2
PATH="$HOME/.opencode/bin:$HOME/.local/bin:$HOME/.bun/bin:$PATH"; export PATH
case "$folder" in "~") folder=$HOME ;; "~/"*) folder="$HOME/${folder#??}" ;; esac
if ! cd -- "$folder"; then echo "There is no folder $folder on this computer."; exec "${SHELL:-sh}"; fi
if ! command -v opencode >/dev/null 2>&1; then
  echo "opencode is not installed on this computer. Install it here with:"
  echo "  curl -fsSL %(installer)s | bash"
  exec "${SHELL:-sh}"
fi
too_old() {
  echo "opencode on this computer is older than %(minimum)s, which firemine needs. Install the new one here with:"
  echo "  curl -fsSL %(installer)s | bash"
  exec "${SHELL:-sh}"
}
case "$(opencode --version 2>/dev/null)" in %(too_old)s esac
OPENCODE_CONFIG_CONTENT=$config exec opencode --standalone
""" % {"installer": INSTALLER, "minimum": ".".join(map(str, MINIMUM)), "too_old": TOO_OLD}
# The folders inside folder $1 of the other computer (its home without one), for the folder chooser: a mark, so that
# whatever a login script prints before it is skipped, then the folder, the home, and a folder name on each line.
LIST_MARK = "@@firemine-folders@@"
LIST_THERE = """folder=$1
case "$folder" in ""|"~") folder=$HOME ;; "~/"*) folder="$HOME/${folder#??}" ;; esac
cd -- "$folder" 2>/dev/null || exit 3
echo "%s"; pwd; echo "$HOME"
for name in */; do [ -d "$name" ] && printf "%%s\\n" "${name%%/}"; done
exit 0
""" % LIST_MARK
# opencode's server on the other computer: in folder $1 with configuration $2, on loopback port $3. Its password
# comes on standard input, so it is in no command line there. The connection stays open as that input: when it
# closes (the launcher stopped the interface, or went away) the server is ended; when the server ends, so does this.
SERVE_THERE = """folder=$1; config=$2; port=$3
PATH="$HOME/.opencode/bin:$HOME/.local/bin:$HOME/.bun/bin:$PATH"; export PATH
case "$folder" in "~") folder=$HOME ;; "~/"*) folder="$HOME/${folder#??}" ;; esac
cd -- "$folder" 2>/dev/null || { echo "firemine: no folder $folder on this computer"; exit 3; }
command -v opencode >/dev/null 2>&1 || { echo "firemine: opencode is not installed on this computer"; exit 4; }
too_old() { echo "firemine: opencode on this computer is older than %(minimum)s"; exit 7; }
case "$(opencode --version 2>/dev/null)" in %(too_old)s esac
IFS= read -r secret || exit 5
exec 3<&0
OPENCODE_CONFIG_CONTENT=$config OPENCODE_PASSWORD=$secret opencode serve --hostname 127.0.0.1 --port "$port" </dev/null &
server=$!
(cat <&3; kill "$server") >/dev/null 2>&1 &
wait "$server"
""" % {"minimum": ".".join(map(str, MINIMUM)), "too_old": TOO_OLD}
THERE_CODES = {255: "ssh_not_connected", 3: "not_a_folder", 4: "opencode_not_there",
               7: "opencode_too_old"}  # how ssh and SERVE_THERE end
# opencode's own installer, run on the other computer when the user asks for it there
INSTALL_THERE = """if command -v curl >/dev/null 2>&1; then curl -fsSL %(installer)s | bash
elif command -v wget >/dev/null 2>&1; then wget -qO- %(installer)s | bash
else echo "firemine: neither curl nor wget on this computer"; exit 6; fi
""" % {"installer": INSTALLER}
# One login serves the folder chooser and opencode: ssh keeps the connection of a login made in a terminal open this
# long after its last use, and the launcher's own ssh commands, which cannot ask for a password, go through it.
SSH_PERSIST_S = 900


class OpencodeError(ValueError):
    pass


class RemoteError(OpencodeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def default_path(env=None) -> str:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "opencode", "opencode.json")


def base_url(config: dict) -> str:
    host = config["host"]
    host = "127.0.0.1" if host in ("0.0.0.0", "::") else "[%s]" % host if ":" in host else host
    return "http://%s:%d/v1" % (host, config["port"])


def _context(view: dict) -> int:
    """The context a start of the model gets: the adopted engine's, made for the adopted context ("start" of the view), else the
    matrix's choice. A broken engine gets none; while it still runs, its model has the context that it was started with."""
    start, decision = view.get("start") or {}, view.get("decision") or {}
    context, engine = start.get("max_context"), decision.get("choice")
    if start.get("problem"):
        context, engine = view["options"]["start"]["options"].get("max_context"), start["engine"]
    row = (decision.get("engines") or {}).get(engine) or {}
    return int(context or (row.get("config") or {}).get("max_context") or DEFAULT_CONTEXT)


def _engine_row(view: dict) -> dict:
    """The matrix's row of the engine that a start of the model is on: the adopted start's, else the matrix's choice."""
    decision = view.get("decision") or {}
    return (decision.get("engines") or {}).get((view.get("start") or {}).get("engine") or decision.get("choice")) or {}


def _speed(view: dict) -> float:
    """The decode speed measured on this machine for the engine that a start of the model is on; 0 for one that was not measured."""
    return (((_engine_row(view).get("measured") or {}).get("decode_tok_s") or {}).get("median")) or 0


def _broken(view: dict) -> bool:
    """Whether the engine that a start of the model is on lost a part of what it needs (`App.engine_problems`): the adopted start's, which was looked at with its patch, else the matrix's choice."""
    if view.get("start"):
        return bool(view["start"].get("problem"))
    return any(warning["code"] == "engine_broken" for warning in _engine_row(view).get("warnings") or [])


def provider_entry(config: dict, models: list, running=None) -> dict:
    """`models`: App.models() views. A model that no engine can run is left out, and so is one whose engine is broken, but for `running`, the id of the model that the engine in memory
    serves: after an update of the system that engine still answers, and it could not start again once another model has taken its place. The model with the longest context comes first,
    of two that are equal in it the faster one: a client that names none begins with the first (`default_model`)."""
    listed = {}
    for view in sorted(models, key=lambda view: (-_context(view), -_speed(view))):
        if (view.get("decision") or {}).get("choice") and not view.get("media") and (view["id"] == running or not _broken(view)):  # image and video models serve no /v1
            context = _context(view)
            listed[view["id"]] = {"name": view["name"],
                                  "limit": {"context": context, "output": min(MAX_OUTPUT, context // 4)}}
    options = {"baseURL": base_url(config)}
    if config.get("api_key"):
        options["apiKey"] = "{env:%s}" % KEY_VARIABLE  # opencode reads the key from its environment
    return {"npm": "@ai-sdk/openai-compatible", "name": "firemine (local)", "options": options, "models": listed}


def read(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise OpencodeError("%s cannot be read as JSON (%s): add the provider by hand" % (path, error)) from error
    if not isinstance(data, dict) or not isinstance(data.get("provider", {}), dict):
        raise OpencodeError("%s is not an opencode configuration object" % path)
    return data


def installed(path: str, entry: dict) -> bool:
    try:
        return read(path).get("provider", {}).get(PROVIDER) == entry
    except OpencodeError:
        return False


def install(path: str, entry: dict) -> dict:
    """Write `entry` as provider "firemine" into `path`; returns the document written."""
    data = read(path)
    data.setdefault("$schema", SCHEMA)
    data.setdefault("provider", {})[PROVIDER] = entry
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    os.replace(temporary, path)
    return data


def search_path(env=None) -> str:
    """PATH, then the folders opencode's installers use: a desktop session's PATH may lack them."""
    env = os.environ if env is None else env
    home = os.path.expanduser("~")
    extra = [os.path.join(home, *parts) for parts in ((".local", "bin"), (".opencode", "bin"), (".bun", "bin"), (".local", "share", "node", "bin"))]
    return os.pathsep.join([entry for entry in (env.get("PATH") or "").split(os.pathsep) if entry] + extra)


def find_program(config: dict, env=None):
    """The opencode executable: `opencode.bin` of the config, else the first one on the search path; None without one."""
    return (config.get("opencode") or {}).get("bin") or shutil.which("opencode", path=search_path(env))


def check_version(program: str) -> str:
    """What `program --version` prints; OpencodeError unless that is opencode MINIMUM or later (see the module's
    text; opencode 1 prints a bare number)."""
    try:
        done = subprocess.run([program, "--version"], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise OpencodeError("%s --version did not answer: %s" % (program, error)) from error
    said = (done.stdout or done.stderr).decode("utf-8", "replace").strip()
    found = VERSION.match(said)
    if done.returncode != 0 or not found or tuple(int(part) for part in found.groups()) < MINIMUM:
        raise OpencodeError("%s is older than opencode %s: --version says %r"
                            % (program, ".".join(map(str, MINIMUM)), said[:80]))
    return said


def find_terminal(config: dict, env=None):
    """The terminal's argv up to the command it runs: `opencode.terminal` of the config, else the first of TERMINALS
    that is installed; None without one."""
    configured = (config.get("opencode") or {}).get("terminal")
    if configured:
        return list(configured)
    for name, arguments in TERMINALS:
        found = shutil.which(name, path=search_path(env))
        if found:
            return [found, *arguments]
    return None


def folders(path: str) -> dict:
    """The folders inside `path`, hidden ones left out, for the folder chooser."""
    if not os.path.isabs(path):
        raise OpencodeError("%s is not an absolute path" % path)
    path = os.path.normpath(path)
    if not os.path.isdir(path):
        raise OpencodeError("%s is not a folder" % path)
    try:
        with os.scandir(path) as entries:
            names = [entry.name for entry in entries if not entry.name.startswith(".") and _is_dir(entry)]
    except OSError as error:
        raise OpencodeError("%s cannot be read: %s" % (path, error.strerror)) from error
    parent = os.path.dirname(path)
    return {"path": path, "parent": parent if parent != path else None, "folders": sorted(names, key=str.lower)}


def _is_dir(entry) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def ssh_options(control_dir: str, port, master: str) -> list:
    """ssh's options for the shared connection to a computer: its socket is in `control_dir`, named by ssh after the
    user, host and port. `master`: "yes" opens it, "auto" uses it or opens it, "no" only uses it."""
    return ["-o", "ControlMaster=" + master, "-o", "ControlPath=" + os.path.join(control_dir, "%C"),
            "-o", "ControlPersist=%d" % SSH_PERSIST_S, *(["-p", str(port)] if port else [])]


def ssh_connected(ssh: str, target: str, port, control_dir: str) -> bool:
    """Whether a login to `target` is open (a terminal's, or opencode's own connection)."""
    try:
        check = subprocess.run([ssh, *ssh_options(control_dir, port, "no"), "-O", "check", "--", target],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return check.returncode == 0


def ssh_login_command(ssh: str, target: str, port, control_dir: str) -> list:
    """For a terminal: log in to `target` (ssh asks there for what it needs), then leave the connection open in the
    background and return, so the window closes."""
    return [ssh, *ssh_options(control_dir, port, "yes"), "-fN", "--", target]


def ssh_folders(ssh: str, target: str, port, path: str, control_dir: str) -> dict:
    """`folders` for another computer, through an open login or a key (ssh is told never to ask). RemoteError
    "ssh_not_connected" without either, "not_a_folder", or "ssh_failed"."""
    there = " ".join(shlex.quote(part) for part in ("sh", "-c", LIST_THERE, "sh", path))
    argv = [ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", *ssh_options(control_dir, port, "no"), "--", target, there]
    try:
        listing = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
    except subprocess.TimeoutExpired as error:
        raise RemoteError("ssh_failed", "%s did not answer in 20 s" % target) from error
    except OSError as error:
        raise RemoteError("ssh_failed", "ssh did not start: %s" % error.strerror) from error
    said = listing.stderr.decode("utf-8", "replace").strip().splitlines()
    if listing.returncode == 255:  # ssh's own failure: no route, or no login it could use without asking
        raise RemoteError("ssh_not_connected", "no open login to %s: %s" % (target, said[-1] if said else ""))
    if listing.returncode == 3:
        raise RemoteError("not_a_folder", "%s is not a folder on %s" % (path or "~", target))
    lines = listing.stdout.decode("utf-8", "replace").split("\n")
    if listing.returncode != 0 or LIST_MARK not in lines:
        raise RemoteError("ssh_failed", "%s could not list its folders: %s" % (target, said[-1] if said else ""))
    lines = lines[lines.index(LIST_MARK) + 1:]
    here, home = lines[0], lines[1]
    return {"path": here, "parent": posixpath.dirname(here) if here != "/" else None, "home": home,
            "folders": sorted((name for name in lines[2:] if name), key=str.lower)}


def _provider_there(entry: dict, tunnel_port: int, model=None) -> str:
    """opencode's configuration for the other computer: this launcher as provider, at the forwarded port, and `model`
    (a registered model's id) as the model when one is given."""
    config = {"$schema": SCHEMA, "provider": {PROVIDER: {
        **entry, "options": {**entry["options"], "baseURL": "http://127.0.0.1:%d/v1" % tunnel_port}}}}
    if model:
        config["model"] = "%s/%s" % (PROVIDER, model)
    return json.dumps(config, ensure_ascii=False)


def _batch(ssh: str, target: str, port, control_dir: str, *forwards: str) -> list:
    """An ssh command line of the launcher's own: through the open login, never asking for anything."""
    return [ssh, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ExitOnForwardFailure=yes",
            *ssh_options(control_dir, port, "no"), *forwards, "--", target]


def ssh_serve(ssh: str, target: str, port, folder: str, entry: dict, launcher_port: int, control_dir: str):
    """For `Remote.start`: opencode's server in `folder` of computer `target`, reached here through a forwarded port.
    Returns the function that, for the local `host` and `port` to listen on, gives the ssh command line and the
    function that takes the forwards back."""
    there, tunnel = 20000 + secrets.randbelow(20000), 40000 + secrets.randbelow(20000)

    def command(host: str, local_port: int) -> tuple:
        forwards = ["-L", "%s:%d:127.0.0.1:%d" % (host, local_port, there), "-R", "%d:127.0.0.1:%d" % (tunnel, launcher_port)]
        run = " ".join(shlex.quote(part) for part in (
            "sh", "-c", SERVE_THERE, "sh", folder, _provider_there(entry, tunnel), str(there)))

        def undo() -> None:  # forwards asked through a shared connection outlive the command that asked
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run([ssh, *ssh_options(control_dir, port, "no"), "-O", "cancel", *forwards, "--", target],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=8)

        return [*_batch(ssh, target, port, control_dir, *forwards), run], undo

    return command


def ssh_install(ssh: str, target: str, port, control_dir: str) -> dict:
    """Run opencode's installer on computer `target`, through the open login. {ok, output: its last lines}."""
    there = " ".join(shlex.quote(part) for part in ("sh", "-c", INSTALL_THERE))
    try:
        done = subprocess.run([*_batch(ssh, target, port, control_dir), there], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    except subprocess.TimeoutExpired as error:
        raise RemoteError("ssh_failed", "the installer on %s did not end in 10 minutes" % target) from error
    except OSError as error:
        raise RemoteError("ssh_failed", "ssh did not start: %s" % error.strerror) from error
    lines = done.stdout.decode("utf-8", "replace").strip().splitlines()
    if done.returncode == 255:
        raise RemoteError("ssh_not_connected", "no open login to %s: %s" % (target, lines[-1] if lines else ""))
    return {"ok": done.returncode == 0, "output": "\n".join(lines[-15:])}


def ssh_command(ssh: str, target: str, port, folder: str, entry: dict, launcher_port: int, tunnel_port: int,
                control_dir: str, model=None) -> list:
    """The ssh command that opens opencode in `folder` of computer `target`, with this launcher as its provider.
    opencode runs there, so its commands do; the models stay here: `-R` gives the other computer a loopback port that
    leads to this launcher for as long as the connection lasts, and the provider entry names that port. The entry, and
    the model when one is given, travel as OPENCODE_CONFIG_CONTENT: nothing is written on the other computer."""
    there = " ".join(shlex.quote(part) for part in (
        "sh", "-c", ON_THE_OTHER_COMPUTER, "sh", folder, _provider_there(entry, tunnel_port, model)))
    return [ssh, "-t", "-o", "ExitOnForwardFailure=yes", "-R", "%d:127.0.0.1:%d" % (tunnel_port, launcher_port),
            *ssh_options(control_dir, port, "auto"), "--", target, there]


def launch(program: str, terminal: list, folder: str, model=None, env=None) -> list:
    """Start opencode in `folder` in a new terminal window, on a server of its own started from environment `env`, on
    `model` (a registered model's id) when one is given. The model is set in the command line, by the env program,
    since a terminal may start its windows from an environment of its own. Returns the argv started. OpencodeError
    when the terminal does not start or ends at once with an error."""
    command = [program, "--standalone"]
    if model:
        command = ["env", "OPENCODE_CONFIG_CONTENT=" + json.dumps({"model": "%s/%s" % (PROVIDER, model)}), *command]
    return open_terminal(terminal, folder, command, env)


def find_claude_code(config: dict, env=None):
    """The Claude Code executable: `claude_code.bin` of the config, else the first `claude` on the search path."""
    return (config.get("claude_code") or {}).get("bin") or shutil.which("claude", path=search_path(env))


def brain(config: dict, models: dict):
    """The brain, `claude_code.model` as the configuration file names it now (`config.brain`), when it is a key of `models` (the
    registered models some engine can run: `provider_entry`'s `models`), else None."""
    named = config_module.brain(config)
    return named if named in models else None


def default_model(config: dict, models: dict, ready) -> str | None:
    """The registered model Claude Code starts on when none is named: the brain when it is runnable, else `ready` (the
    model the engine runs, None when none is ready) when it is runnable, else the first runnable one, which has the longest
    context (`provider_entry`); None without any."""
    return brain(config, models) or (ready if ready in models else next(iter(models), None))


def claude_code_environment(base_url: str, model: str, token: str, context: int) -> list:
    """The NAME=value settings that point Claude Code at this launcher's /v1/messages (llama.cpp and Strata both speak
    that dialect) and at registered model `model` for every role it names a model for, so one model serves the chat and
    its small background requests. The attribution header Claude Code adds to the system prompt changes with every
    request and would defeat the engines' prompt caches; the non-essential traffic is the update and telemetry calls.
    Claude Code assumes 200000 tokens for a model id it does not know: `context` is the model's real window, the one
    opencode gets (CLAUDE_CODE_MAX_CONTEXT_TOKENS), so it compacts where the engine's context ends."""
    return ["ANTHROPIC_BASE_URL=" + base_url, "ANTHROPIC_AUTH_TOKEN=" + token, "ANTHROPIC_MODEL=" + model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL=" + model, "ANTHROPIC_DEFAULT_SONNET_MODEL=" + model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL=" + model, "ANTHROPIC_SMALL_FAST_MODEL=" + model,
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS=%d" % context, "CLAUDE_CODE_ATTRIBUTION_HEADER=0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1"]


# What a Claude Code session puts in its children's environment besides CLAUDE_CODE_* (its session id, messaging socket,
# entrypoint, and CLAUDE_CODE_CHILD_SESSION, which turns transcript saving off). The launcher can itself run under Claude
# Code; a Claude Code it starts is a session of its own and gets its CLAUDE_CODE_* settings from claude_code_environment.
CLAUDE_SESSION_VARIABLES = ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_AGENT_SDK_VERSION")


def claude_session_variables(env: dict) -> list:
    """The names in `env` that belong to a Claude Code session the launcher was started from."""
    return sorted(name for name in env if name.startswith("CLAUDE_CODE_") or name in CLAUDE_SESSION_VARIABLES)


# How long, in milliseconds, a command of Claude Code's Bash tool (by default and at most) and a request to the model may take:
# two hours. Claude Code stops a command after two minutes by default (ten at most) and a request after ten, but overgear's
# `wait` holds one tool call for a whole series (one lock hold, up to RULES.json's 120 minutes) and the executor of `exec` gives
# its Bash tool no timeout, and the next request of the local model waits for the GPU to be released (httpd.App.switch_model).
# Only the sessions the launcher starts as processes get them (`firemine claude`, the page's).
CLAUDE_CODE_LONG_TIMEOUT_MS = "7200000"


def claude_code_process_environment(base_url: str, model: str, token: str, context: int, env=None) -> dict:
    """`env` (the process environment by default) without a parent Claude Code session's variables, with the Claude
    Code settings of `claude_code_environment`, the two-hour timeouts of CLAUDE_CODE_LONG_TIMEOUT_MS, and a PATH that holds
    the folders the installers use (a desktop session's lacks them)."""
    base = dict(os.environ if env is None else env)
    for name in claude_session_variables(base):
        del base[name]
    base["PATH"] = search_path(base)
    base.update(BASH_DEFAULT_TIMEOUT_MS=CLAUDE_CODE_LONG_TIMEOUT_MS, BASH_MAX_TIMEOUT_MS=CLAUDE_CODE_LONG_TIMEOUT_MS,
                API_TIMEOUT_MS=CLAUDE_CODE_LONG_TIMEOUT_MS)
    return {**base, **dict(item.split("=", 1) for item in claude_code_environment(base_url, model, token, context))}


STATUS_LINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "claude-statusline")


# A Claude Code on a local model loads neither the user's own Claude Code settings (their plugins, hooks, permissions)
# nor any MCP server: their skills and tools went into every prompt, about 8,000 of its 24,000 tokens on 2026-11-07,
# and the engine reads all of them again whenever its prompt cache misses. The project's own settings still apply.
LIGHT_SESSION = ["--strict-mcp-config", "--setting-sources", "project,local"]

# Nor does it start subagents: the Agent tool (Claude Code 2.1.300 lists it as Task) and Workflow, which starts groups of
# them, are removed. An engine here serves one request at a time, so subagents wait in its queue and each switch between
# conversations reads a prompt of 20,000 to 30,000 tokens again; one agent alone finishes sooner (docs/amd-rdna3.md,
# "Request slots with a coding agent's load"). The `=` keeps the option, which takes a list, from taking the next argument.
NO_SUBAGENTS = ["--disallowedTools=Agent,Workflow"]


def claude_code_flags(skip_permissions: bool = False) -> list:
    """The flags of a Claude Code on a local model, whoever starts it (overgear's driver too): a light session without
    subagents, and with `claude_code.skip_permissions` --dangerously-skip-permissions (no permission question at all)."""
    return [*LIGHT_SESSION, *NO_SUBAGENTS, *(["--dangerously-skip-permissions"] if skip_permissions else [])]


def claude_code_arguments(skip_permissions: bool = False) -> list:
    """Arguments for a Claude Code the launcher starts in a terminal: claude_code_flags, and a status line that shows
    the engine's speed. They apply to that run only (--settings), not to the user's own Claude Code settings."""
    return [*claude_code_flags(skip_permissions),
            "--settings", json.dumps({"statusLine": {"type": "command", "command": STATUS_LINE}})]


def launch_claude_code(program: str, terminal: list, folder: str, model: str, base_url: str, token: str, context: int,
                       env=None, skip_permissions: bool = False) -> list:
    """Start Claude Code in `folder` in a new terminal window, talking to `base_url` (this launcher) with `model`. The
    settings go in the command line, by the env program, since a terminal may start its windows from an environment of
    its own; the env program also unsets a parent Claude Code session's variables. The window stays open when Claude
    Code ends with an error. OpencodeError when the terminal does not start."""
    base = dict(os.environ if env is None else env)
    inherited = claude_session_variables(base)
    command = ["env", *(item for name in inherited for item in ("-u", name)),
               *claude_code_environment(base_url, model, token, context), program, *claude_code_arguments(skip_permissions)]
    return open_terminal(terminal, folder, command, {k: v for k, v in base.items() if k not in inherited},
                         keep_on_error=True)


def open_terminal(terminal: list, folder: str, command: list, env=None, keep_on_error: bool = False) -> list:
    """Run `command` in `folder` in a new terminal window; with `keep_on_error` the window stays when it fails."""
    argv = [*terminal, "sh", "-c", IN_FOLDER_KEEP if keep_on_error else IN_FOLDER, "sh", folder, *command]
    # The terminal's messages go to a file, not a pipe: a terminal that forks and returns at once (cosmic-term) leaves
    # the window's process holding the other end, and reading a pipe to its end would wait for the window to close.
    with tempfile.TemporaryFile() as messages:
        try:
            process = subprocess.Popen(argv, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=messages, start_new_session=True)
        except OSError as error:
            raise OpencodeError("%s did not start: %s" % (terminal[0], error.strerror)) from error
        try:
            code = process.wait(timeout=0.5)  # a terminal without a display ends here with an error
        except subprocess.TimeoutExpired:
            threading.Thread(target=process.wait, daemon=True).start()  # reaped when its window closes
            return argv
        if code != 0:
            messages.seek(0)
            lines = messages.read().decode("utf-8", "replace").strip().splitlines()
            raise OpencodeError("%s ended with code %d: %s" % (terminal[0], code, lines[-1] if lines else ""))
    return argv


def lan_address():
    """This computer's address on the local network, or None without a route."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # sends nothing: it only asks which address a route would use
            return probe.getsockname()[0]
    except OSError:
        return None


def resolves(host: str):
    """Whether the world's name service knows `host` yet: True, False, or None when that cannot be asked.
    A tunnel's name exists a few seconds after the tunnel. This computer's own resolver is not asked: one that is
    asked too early remembers that the name does not exist, and the address then fails here for minutes."""
    request = urllib.request.Request(NAME_SERVICE + host, headers={"Accept": "application/dns-json"})
    try:
        with urllib.request.urlopen(request, timeout=4) as response:
            return bool(json.load(response).get("Answer"))
    except (OSError, ValueError, urllib.error.URLError):
        return None


def _free_port(first: int, host: str) -> int:
    for port in range(first, first + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
                return port
            except OSError:
                continue
    raise RemoteError("remote_failed", "no free port from %d to %d" % (first, first + 49))


def _end(process, grace_s: float = 5.0) -> None:
    """Stop `process` and the processes it started (it leads its own session)."""
    if process is None or process.poll() is not None:
        return
    with contextlib.suppress(OSError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _tail(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            lines = stream.read().strip().splitlines()
    except OSError:
        return ""
    return lines[-1] if lines else ""


def _call(port: int, password: str, method: str, path: str, body=None, timeout: float = 5.0) -> tuple:
    """One request to the API of opencode's server on loopback port `port`, as its user: (status, its JSON or None).
    OSError or http.client.HTTPException when the server does not answer."""
    headers = {"Authorization": "Basic " + base64.b64encode(("%s:%s" % (SERVER_USER, password)).encode()).decode()}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse()
        raw = response.read()
    finally:
        connection.close()
    try:
        return response.status, json.loads(raw) if raw else None
    except ValueError:
        return response.status, None


class Remote:
    """One opencode server with its web page at a time. `access` "local": it listens on loopback. "lan": on every
    interface of this computer. "public": on loopback, and a cloudflared quick tunnel gives it an https address.
    `address` is where another device finds it (None for "local"), `local_address` where this computer does; the
    run's password signs in there too, through the page's connection form, where `link` is not used. `name_late`: the
    name of a public address could not be found within `tunnel_s`, and cannot yet; the address works when it can."""

    def __init__(self, log_dir: str, ready_s: float = 30.0, tunnel_s: float = 45.0, name_known=resolves):
        self.log_dir, self.ready_s, self.tunnel_s, self.name_known = log_dir, ready_s, tunnel_s, name_known
        self._lock = threading.Lock()
        self._server = self._tunnel = self._undo = self._port = None
        self._state = None
        atexit.register(self.stop)

    def status(self) -> dict:
        with self._lock:
            if self._state and self._server.poll() is not None:  # the server ended by itself: its tunnel goes too
                self._stop()
            if self._state and self._state["name_late"]:
                self._state["name_late"] = self.name_known(self._state["address"].split("/")[2]) is False
            return {"running": True, **self._state} if self._state else {"running": False}

    def start(self, folder: str, access: str, first_port: int, program=None, env=None, cloudflared=None,
              there=None, target=None) -> dict:
        """Start opencode's server in `folder`: `program` here, or with `there` (from `ssh_serve`) on computer
        `target`, behind a port ssh forwards."""
        with self._lock:
            if self._state and self._server.poll() is None:
                raise RemoteError("remote_running", "opencode's interface is already open in %s" % self._state["path"])
            self._stop()
            os.makedirs(self.log_dir, exist_ok=True)
            host = "0.0.0.0" if access == "lan" else "127.0.0.1"
            port = _free_port(first_port, host)
            password = secrets.token_urlsafe(18)
            server_log = os.path.join(self.log_dir, "opencode-remote.log")
            try:
                with open(server_log, "w") as log:
                    if there is None:
                        self._server = subprocess.Popen(
                            [program, "serve", "--hostname", host, "--port", str(port)], cwd=folder,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**(os.environ if env is None else env), "OPENCODE_PASSWORD": password})
                    else:
                        argv, self._undo = there(host, port)
                        self._server = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                                        start_new_session=True)
                        self._server.stdin.write((password + "\n").encode())  # and it stays open: see SERVE_THERE
                        self._server.stdin.flush()
                self._port = port
                self._wait(lambda: self._ready(port, password), self._server, self.ready_s, "opencode", server_log,
                           THERE_CODES if there is not None else None)
                self._open_session(port, password)
                address, late = None, False
                if access == "public":
                    tunnel_log = os.path.join(self.log_dir, "opencode-tunnel.log")
                    with open(tunnel_log, "w") as log:
                        self._tunnel = subprocess.Popen(
                            [cloudflared, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:%d" % port],
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    found = []

                    def connected() -> bool:  # the address is printed first; asked for before it is connected, a
                        text = _read_text(tunnel_log)  # resolver remembers that the name does not exist
                        found[:] = TUNNEL_ADDRESS.findall(text)
                        return bool(found) and TUNNEL_CONNECTED in text

                    self._wait(connected, self._tunnel, self.tunnel_s, "cloudflared", tunnel_log)
                    address = found[0] + "/"
                    # given out once the name can be found, so the first try from a phone does not fail; a name that takes
                    # minutes (more than three on 2026-12-22) is said to be late, and the page is open here all the same
                    host, asked = address.split("/")[2], [None]
                    try:
                        self._wait(lambda: asked.__setitem__(0, self.name_known(host)) or asked[0] is not False,
                                   self._tunnel, self.tunnel_s, "the tunnel's name", tunnel_log)
                    except RemoteError:
                        if self._tunnel.poll() is not None:
                            raise
                        late = True
                    if asked[0] is None:  # the name service cannot be asked: the usual few seconds instead
                        time.sleep(min(6.0, self.tunnel_s))
                elif access == "lan":
                    local = lan_address()
                    address = "http://%s:%d/" % (local, port) if local else None
            except BaseException:
                self._stop()
                raise
            self._state = {"path": folder, "target": target, "access": access, "address": address, "name_late": late,
                           "local_address": "http://127.0.0.1:%d/" % port, "password": password,
                           "started_at": time.time()}
            return {"running": True, **self._state}

    def link(self, here: bool) -> dict:
        """{link, expires_in}: a link the server made that signs a browser in to the page, once, for `expires_in`
        seconds; for this computer with `here`, else for the address another device uses. RemoteError
        "remote_not_running" without a run, "remote_failed" when the server makes none."""
        with self._lock:
            if not self._state or self._server.poll() is not None:
                raise RemoteError("remote_not_running", "opencode's interface is not open")
            port, password = self._port, self._state["password"]
            base = self._state["address"] if self._state["address"] and not here else self._state["local_address"]
        try:
            status, made = _call(port, password, "POST", "/api/pair")
        except (OSError, http.client.HTTPException) as error:
            raise RemoteError("remote_failed", "opencode's server did not answer: %s" % error) from error
        if status != 200 or not isinstance(made, dict) or not isinstance(made.get("code"), str):
            raise RemoteError("remote_failed", "opencode's server made no link (answer %d)" % status)
        return {"link": base + "auth/connect/" + urllib.parse.quote(made["code"], safe=""),
                "expires_in": made.get("expires_in")}

    def stop(self) -> dict:
        with self._lock:
            self._stop()
            return {"running": False}

    def _stop(self) -> None:
        _end(self._tunnel)
        if self._server is not None and self._server.stdin is not None:
            with contextlib.suppress(OSError):
                self._server.stdin.close()  # the server on the other computer ends with its input
        _end(self._server)
        if self._undo is not None:
            self._undo()
        self._server = self._tunnel = self._state = self._undo = self._port = None

    @staticmethod
    def _ready(port: int, password: str) -> bool:
        """Whether the server's API answers. The page answers before it, and without the password: not a sign."""
        try:
            status = _call(port, password, "GET", "/api/info", timeout=2)[0]
        except (OSError, http.client.HTTPException):
            return False
        if status == 401:
            raise RemoteError("remote_failed", "opencode's server refused the run's password")
        return status == 200

    @staticmethod
    def _open_session(port: int, password: str) -> None:
        """A new session in the server's working folder: the page lists every project of the user, the latest
        sessions first. The sessions an earlier run made there that nobody touched go: marked, never changed since
        made (`time`), with no message and no session below them (a subagent's), and neither a fork nor below
        another (both inherit the mark). opencode's DELETE also deletes the sessions below."""
        try:
            status, made = _call(port, password, "POST", "/api/session", {"metadata": SESSION_MARK})
        except (OSError, http.client.HTTPException) as error:
            raise RemoteError("remote_failed", "opencode's server did not answer: %s" % error) from error
        session = made.get("data") if isinstance(made, dict) else None
        if status != 200 or not isinstance(session, dict) or not session.get("id"):
            raise RemoteError("remote_failed", "opencode's server made no session (answer %d)" % status)
        folder = (session.get("location") or {}).get("directory")
        if not folder:
            return
        with contextlib.suppress(OSError, http.client.HTTPException):  # tidying only: the page works without it
            query = urllib.parse.urlencode({"directory": folder, "limit": 50})
            status, listed = _call(port, password, "GET", "/api/session?" + query)
            sessions = listed.get("data") if status == 200 and isinstance(listed, dict) else None
            for old in sessions if isinstance(sessions, list) else []:
                if not (isinstance(old, dict) and isinstance(old.get("id"), str) and old["id"] != session["id"]
                        and old.get("metadata") == SESSION_MARK and not old.get("parentID") and not old.get("fork")
                        and isinstance(old.get("time"), dict) and old["time"].get("created") is not None
                        and old["time"].get("updated") == old["time"]["created"]):
                    continue
                path = "/api/session/" + urllib.parse.quote(old["id"], safe="")
                messages = _call(port, password, "GET", path + "/message?limit=1")
                below = _call(port, password, "GET",
                              "/api/session?" + urllib.parse.urlencode({"parentID": old["id"], "limit": 1}))
                if all(status == 200 and isinstance(found, dict) and found.get("data") == []
                       for status, found in (messages, below)):
                    _call(port, password, "DELETE", path)

    @staticmethod
    def _wait(done, process, seconds: float, name: str, log: str, codes=None) -> None:
        deadline = time.monotonic() + seconds
        while not done():
            if process.poll() is not None:
                raise RemoteError((codes or {}).get(process.returncode, "remote_failed"),
                                  "%s ended with code %d: %s" % (name, process.returncode, _tail(log)))
            if time.monotonic() > deadline:
                raise RemoteError("remote_failed", "%s was not ready after %.0f s: %s" % (name, seconds, _tail(log)))
            time.sleep(0.2)


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read()
    except OSError:
        return ""
