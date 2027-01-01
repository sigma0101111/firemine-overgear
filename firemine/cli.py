"""Command line: python3 -m firemine <command> (scripts/firemine wraps it).

classify, add, remove, models, matrix, engine-env and report work on the local files directly; start, stop, status
and bench talk to the running launcher (`firemine serve`), which owns the engine process.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import http.client
import json
import os
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.request

from . import __version__, cardroom, classify, config as config_module, engines, hardware, httpd, jsonstore, matrix, opencode, report
from .benchdb import BenchDB
from .engines.base import DRAFTERS
from .engines.llama import FLAVOURS, LOAD_MODES
from .notice import keep_trying
from .registry import Registry
from .supervisor import ACTIVE_STATES, Supervisor, launcher_slice, process_alive, stop_wait_s

GIB = 1 << 30
# The folder the machine is read from (`/sys`, `/proc` and the ROCm version file under it), the tests' own hook: a launcher that a test starts as a process reads the fake tree of
# `tests/launcher/fixtures.fake_sysfs` that this names, and not the card and the RAM of the computer that runs the test, which may hold a real engine. It is no key of the configuration.
ROOT_VARIABLE = "FIREMINE_ROOT"


class CliError(Exception):
    pass


# ------------------------------------------------------------ parser

def _common_options(parser: argparse.ArgumentParser, default) -> None:
    parser.add_argument("--config", default=default, help="config file (default ~/.config/firemine/config.json)")
    parser.add_argument("--data-dir", default=default,
                        help="registry and bench results (default ~/.local/share/firemine)")
    parser.add_argument("--state-dir", default=default, help="logs and run files (default ~/.local/state/firemine)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="firemine", description="firemine launcher: run GGUF models with Strata "
                                     "or llama.cpp on one AMD GPU, with the Control Center web page.")
    parser.add_argument("--version", action="version", version="firemine " + __version__)
    _common_options(parser, None)
    common = argparse.ArgumentParser(add_help=False)
    _common_options(common, argparse.SUPPRESS)  # also accepted after the command, without overriding
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=text, parents=[common])

    serve = command("serve", "run the Control Center and the /v1 proxy")
    serve.add_argument("--host", help="bind address (default 127.0.0.1; others need an API key)")
    serve.add_argument("--port", type=int, help="port (default 8080)")
    serve.add_argument("--api-key-file", help="file holding the API key for /api and /v1")
    serve.add_argument("--gpu", type=int, help="AMD GPU index (default 0)")
    serve.add_argument("--verbose", action="store_true", help="log every HTTP request")
    for name, text in (("classify", "describe a model file and show the engine decision"),
                       ("add", "register a model by its path")):
        model = command(name, text)
        model.add_argument("path", help="GGUF file (shard 1 of a split model), or a directory holding one model")
        model.add_argument("--pack", help="Strata pack directory (default: <gguf dir>/<variant>.pack)")
        model.add_argument("--json", action="store_true", help="print JSON")
    command("remove", "unregister a model (files are not touched)").add_argument("id")
    for name, text in (("models", "list registered models"), ("matrix", "models x engines")):
        command(name, text).add_argument("--json", action="store_true", help="print JSON")
    command("engine-env", "print the variables that every program of a llama.cpp build is started with, one a line, for a start by hand: "
                          "env $(scripts/firemine engine-env llama-vulkan) build-llama/vulkan/bin/llama-server ...").add_argument("engine", choices=sorted(FLAVOURS))
    start = command("start", "start an engine for a registered model (needs `serve`)")
    start.add_argument("--port", type=int, help="the launcher's port (default 8080)")
    start.add_argument("id")
    start.add_argument("--engine", choices=sorted(matrix.ENGINES), help="override the matrix choice")
    start.add_argument("--context", type=int, help="--max-context for the engine")
    start.add_argument("--drafter", choices=DRAFTERS,
                       help="speculative drafter of llama.cpp and strata-q4: mtp (the default: the model's MTP head), dflash2 (code; a "
                            "DFlash2 drafter GGUF for llama.cpp; the pack scripts/strata-q4-prep.sh makes for strata-q4) or dspark "
                            "(llama.cpp alone: a DSpark drafter GGUF). The one drafter GGUF that fits is the default of a GGUF with no MTP head")
    start.add_argument("--moe-cache-mib", type=int, metavar="N",
                       help="llama.cpp's expert cache (llama-next and llama-fm engines): MiB of VRAM for the experts kept in RAM, 0 for none")
    start.add_argument("--moe-cache-cpu-share", type=float, metavar="F",
                       help="llama.cpp's expert cache: the share of its misses the CPU computes, from 0 to 1")
    start.add_argument("--load-mode", choices=LOAD_MODES,
                       help="llama.cpp's -lm: none (the host weights in pinned RAM, which the expert cache's lookup within the graph needs) or mmap")
    start.add_argument("--threads", type=int, metavar="N", help="llama.cpp's -t: the threads that compute the host experts")
    start.add_argument("--draft-ubatch", type=int, metavar="N",
                       help="llama.cpp's --spec-draft-n-ubatch: the draft context's micro-batch (smaller spares VRAM)")
    start.add_argument("--spec", type=int, metavar="N",
                       help="strata-nemochonk's --mtp-depth: the draft tokens a step, 0 for none (the model's MTP block)")
    start.add_argument("--cpu-threads", type=int, metavar="N", help="strata-nemochonk's --cpu-threads: the threads that compute the experts the card does not hold")
    start.add_argument("--chunk", type=int, metavar="N", help="strata-nemochonk's --chunk: the tokens of a prompt read together")
    start.add_argument("--expert-profile", metavar="PATH",
                       help="strata-nemochonk's --expert-profile: `off`, or the file that keeps which experts go to the card first (an absolute path)")
    start.add_argument("--wait", action="store_true", help="wait until the engine is ready")
    command("stop", "stop the running engine (needs `serve`)").add_argument("--port", type=int)
    command("status", "launcher and engine state (needs `serve`)").add_argument("--port", type=int)
    run_bench = command("bench", "benchmark the running engine, or start ID first (needs `serve`)")
    run_bench.add_argument("--port", type=int, help="the launcher's port (default 8080)")
    run_bench.add_argument("id", nargs="?")
    run_bench.add_argument("--suite", choices=["quick", "standard"], default="quick")
    measure = command("calibrate", "measure every engine that runs ID once, then start the fastest (needs `serve`)")
    measure.add_argument("--port", type=int, help="the launcher's port (default 8080)")
    measure.add_argument("id")
    measure.add_argument("--force", action="store_true", help="measure again, also engines that failed before")
    measure.add_argument("--no-start", action="store_true", help="leave the GPU free afterwards")
    measure.add_argument("--engine", action="append", choices=sorted(matrix.ENGINES),
                         help="measure only this engine (repeatable)")
    command("report", "print this PC and what was measured on it as a short block to paste into a public issue (works without `serve`)").add_argument(
        "id", nargs="?", help="registered model id (default: the model that was measured last)")
    code = command("opencode", "add the registered models to opencode as provider `firemine`")
    code.add_argument("--port", type=int, help="the launcher's port (default 8080)")
    code.add_argument("--file", help="opencode configuration file (default ~/.config/opencode/opencode.json)")
    code.add_argument("--print", action="store_true", help="print the provider entry and write nothing")
    claude = command("claude", "run Claude Code in this folder on a registered model (needs `serve`)")
    claude.add_argument("--port", type=int, help="the launcher's port (default 8080)")
    claude.add_argument("--model", help="registered model id (default: claude_code.model when runnable, else the ready one, else the first runnable one)")
    claude.add_argument("--no-skip-permissions", action="store_true",
                        help="do not add --dangerously-skip-permissions although claude_code.skip_permissions is set "
                             "(a headless run whose --allowedTools list must hold, as `overgear exec`)")
    claude.add_argument("--no-memory", action="store_true",
                        help="turn Claude Code's memory off for this run: its folder is named after the working folder and stands in the system "
                             "text, so runs in different folders share no start of the prompt that the engine could keep (overgear's code jobs)")
    claude.add_argument("claude_args", nargs=argparse.REMAINDER, help="after --, arguments for claude itself")
    return parser


def load_config(args) -> dict:
    cli = {"data_dir": args.data_dir, "state_dir": args.state_dir}
    for key in ("host", "port", "api_key_file", "gpu"):
        cli[key] = getattr(args, key, None)
    return config_module.load(cli, file_path=args.config)


# ------------------------------------------------------------ local commands

class RunningEngine:
    """The supervisor of a local command's App. It starts nothing: it says which process holds the card and the RAM for an engine now, and the model that it serves, as the running
    launcher has them in its state folder, and a decision counts that memory as free (`App.decision_hardware`). Without it `firemine opencode`, run while the launcher serves a model,
    wrote a list without that model, and with shorter contexts for others, into the user's opencode configuration."""

    # The launcher's own engine; or the process that holds the GPU for a measurement (overgear), which is the parent of the engine it measures. Each with the key of its start time.
    RECORDS = (("engine.json", "start_ticks"), ("gpu-reservation.json", "pid_start"))

    def __init__(self, state_dir: str):
        self.run_dir = os.path.join(state_dir, "run")

    def status(self) -> dict:
        for name, began in self.RECORDS:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # no such record, or one that is being written
                with open(os.path.join(self.run_dir, name), encoding="utf-8") as stream:
                    record = json.load(stream)
                if process_alive(record["pid"], record[began]):  # a launcher that died leaves its records, and the process id may be another program's now
                    return {"pid": record["pid"], "model_id": record.get("model_id")}  # a measurement serves no registered model
        return {"pid": None, "model_id": None}


def local_app(config: dict) -> httpd.App:
    adapters = engines.from_config(config)
    root = os.environ.get(ROOT_VARIABLE) or "/"
    return httpd.App(config, Registry(config["data_dir"]), BenchDB(config["data_dir"]), RunningEngine(config["state_dir"]), adapters,
                     lambda: hardware.probe(root, config["rocm_path"]), root=root, room=cardroom.Room(root))


def _gb(value) -> str:
    return "?" if value is None else "%.1f GB" % (value / 1e9)


def describe_decision(decision: dict) -> list:
    lines = ["choice: %s (%s) - %s" % (decision["choice"] or "none", decision["basis"] or "-",
                                         decision["reason"]["message"])]
    for name, row in decision["engines"].items():
        state = "runnable" if row["runnable"] else "eligible, not runnable" if row["eligible"] else "not eligible"
        estimate = row.get("estimate") or {}
        measured = row.get("measured")
        speed = ""
        if measured and measured.get("decode_tok_s"):
            speed = ", measured decode median %s tok/s" % measured["decode_tok_s"]["median"]
        elif estimate.get("decode_tok_s"):
            speed = ", decode ~%s tok/s (estimate)" % estimate["decode_tok_s"]
        lines.append("  %s: %s%s" % (name, state, speed))
        for gate in row["gates"]:
            lines.append("    [%s] %s: %s" % ("ok" if gate["ok"] else "FAIL", gate["code"], gate["message"]))
        for warning in row["warnings"]:
            lines.append("    [warn] %s: %s" % (warning["code"], warning["message"]))
        if row["eligible"] and row["config"]:
            lines.append("    suggested: %s" % json.dumps({k: v for k, v in row["config"].items() if v is not None}))
    return lines


def describe_model(descriptor: dict) -> list:
    b = descriptor["bytes"]
    return ["%s  [%s]" % (descriptor["name"], descriptor["arch"]),
            "path: %s" % descriptor["path"],
            "size: %s on disk, experts %s, quantization %s" % (_gb(b["files"]), _gb(b["experts"]),
                                                               descriptor["quant"]["label"])]


def cmd_classify(app: httpd.App, args) -> int:
    options = {"pack_dir": args.pack} if args.pack else {}
    descriptor, decision = app.classify(args.path, options)
    if args.json:
        print(json.dumps({"descriptor": descriptor, "decision": decision}, indent=1))
    else:
        print("\n".join(describe_model(descriptor) + describe_decision(decision)))
    return 0


def cmd_add(app: httpd.App, args) -> int:
    model = app.register(args.path, {"pack_dir": args.pack} if args.pack else {})
    print(json.dumps(model, indent=1) if args.json else "registered %s (%s)" % (model["id"], model["path"]))
    return 0


def cmd_remove(app: httpd.App, args) -> int:
    if not app.registry.remove(args.id):
        raise CliError("no registered model %r" % args.id)
    print("removed %s" % args.id)
    return 0


def cmd_models(app: httpd.App, args) -> int:
    models = app.models()
    if args.json:
        print(json.dumps({"models": models}, indent=1))
        return 0
    for model in models:
        decision = model["decision"] or {}
        outcome = decision.get("choice") or (model["error"] or {}).get("code") or "none"
        label = (model["quant"] or {}).get("label", "?")
        print("%-40s %-12s %-22s -> %s" % (model["id"], model["arch"] or "?", label, outcome))
    if not models:
        print("no models registered: scripts/firemine add <path>")
    return 0


def cmd_matrix(app: httpd.App, args) -> int:
    models = app.models()
    if args.json:
        print(json.dumps({"rows": [m["decision"] for m in models]}, indent=1))
        return 0
    names = sorted(matrix.ENGINES)
    print("%-40s " % "model" + " ".join("%-26s" % n for n in names) + " choice")
    for model in models:
        rows = (model["decision"] or {}).get("engines", {})
        cells = []
        for name in names:
            row = rows.get(name)
            if not row:
                cells.append("%-26s" % "-")
                continue
            flag = "runnable" if row["runnable"] else "eligible" if row["eligible"] else "no"
            speed = (row.get("estimate") or {}).get("decode_tok_s")
            cells.append("%-26s" % (flag + (" ~%s tok/s est." % speed if speed and row["eligible"] else "")))
        print("%-40s " % model["id"] + " ".join(cells) + " " + str((model["decision"] or {}).get("choice")))
    return 0


def cmd_report(app: httpd.App, args) -> int:
    """The block goes to the output and every word for its reader to the error output, so that neither a copy of the block nor a pipe has them."""
    registered = [entry["id"] for entry in app.registry.list() if not (entry.get("descriptor") or {}).get("media")]  # a picture or clip model has no benchmark
    if args.id and args.id not in registered:
        raise CliError("no registered language model %r (`scripts/firemine models` lists them)" % args.id)
    block, measured = report.make(app, args.id)
    print(block, flush=True)
    if not measured:
        print("\nfiremine: nothing measured yet. While `scripts/firemine serve` runs in another terminal:", file=sys.stderr)
        if not registered:
            print("  scripts/firemine add FILE", file=sys.stderr)
        print("  scripts/firemine calibrate %s" % (args.id or (registered[0] if len(registered) == 1 else "ID")), file=sys.stderr)
    print("firemine: read the block before you send it: it shows the name of the model's file", file=sys.stderr)
    return 0


# ------------------------------------------------------------ commands that need the launcher

def another_port(port: int) -> str:
    """What to do when another program has the launcher's port: every command reads the variable, so one line in each terminal is enough."""
    return "`export FIREMINE_PORT=%d` in each terminal" % (port + 10)


def call(config: dict, method: str, path: str, body=None, timeout: float = 30):
    """(status, answer) of the launcher; CliError when it refuses, is not there, or says nothing for `timeout` seconds."""
    host = "127.0.0.1" if config["host"] in ("0.0.0.0", "::", "") else config["host"]
    if ":" in host:
        host = "[%s]" % host
    request = urllib.request.Request("http://%s:%d%s" % (host, config["port"], path), method=method,
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    if config.get("api_key"):
        request.add_header("Authorization", "Bearer " + config["api_key"])
    foreign = CliError("port %d answers, but not as firemine's launcher: another program is there. Start `scripts/firemine serve` on another port, with %s"
                       % (config["port"], another_port(config["port"])))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        try:
            with error:
                refusal = json.loads(error.read())["error"]
            message, code = refusal["message"], refusal["code"]
        except (ValueError, LookupError, TypeError):
            raise foreign from None
        if not isinstance(code, str):  # llama-server, whose own port is 8080 too, puts the number of the HTTP status there
            raise foreign from None
        raise CliError("%s (%s)" % (message, code)) from None
    except (ValueError, http.client.HTTPException):
        raise foreign from None
    except (urllib.error.URLError, OSError) as error:
        raise CliError("the launcher is not answering on port %d (%s): start it with `scripts/firemine serve` in another terminal"
                       % (config["port"], getattr(error, "reason", error))) from None


def _print_status(status: dict) -> None:
    engine = status["engine"]
    print("firemine %s; builds: %s" % (status["version"], ", ".join("%s=%s" % kv for kv in status["builds"].items())))
    print("engine: %s %s %s%s" % (engine["state"], engine["engine"] or "", engine["model_id"] or "",
                                  " port %s" % engine["port"] if engine["port"] else ""))
    if engine.get("error"):
        print("error: %s" % engine["error"])


def wait_state(config: dict, states, start_s: float = 0.0) -> dict:
    """The launcher's status once its engine is in one of `states`, or `stuck`: a card that does not answer is not waited for. The wait is as long as that for a stop (`stop_wait_s`), after the `start_s` of a start,
    which may end in one."""
    deadline = time.monotonic() + start_s + stop_wait_s(config["engine_stop_grace_s"])
    while True:
        status = call(config, "GET", "/api/status")[1]
        if status["engine"]["state"] in (*states, "stuck") or time.monotonic() > deadline:
            return status
        time.sleep(1.0)


def cmd_engine_env(app: httpd.App, args) -> int:
    for name, value in sorted(app.adapters[args.engine].build_env().items(), key=lambda item: (item[1] is not None, item[0])):  # `env` takes its options first
        print("--unset=%s" % name if value is None else "%s=%s" % (name, value))
    return 0


def cmd_start(config: dict, args) -> int:
    options = {**({"max_context": args.context} if args.context else {}), **({"drafter": args.drafter} if args.drafter else {}),
               **{key: getattr(args, key) for key in ("moe_cache_mib", "moe_cache_cpu_share", "load_mode", "threads", "draft_ubatch", "spec",
                                                      "cpu_threads", "chunk", "expert_profile") if getattr(args, key) is not None}}
    engine = call(config, "POST", "/api/engine/start", {"model_id": args.id, "engine": args.engine, "options": options})
    _print_status({**call(config, "GET", "/api/status")[1], "engine": engine[1]})
    if args.wait:
        status = wait_state(config, ("ready", "failed", "stopped"), config["engine_start_timeout_s"])
        _print_status(status)
        return 0 if status["engine"]["state"] == "ready" else 1
    return 0


def cmd_bench(config: dict, args) -> int:
    status = call(config, "GET", "/api/status")[1]
    if args.id and (status["engine"]["model_id"] != args.id or status["engine"]["state"] != "ready"):
        if status["engine"]["state"] in ACTIVE_STATES:  # also one that is still stopping: the start would find it there
            call(config, "POST", "/api/engine/stop", {})  # not for a person: a picture or clip under it goes back to the queue, which goes on by itself
            wait_state(config, ("stopped", "failed"))
            media = call(config, "GET", "/api/media/jobs")[1]
            if (media["paused"] or {}).get("code") == "engine_told_to_stop":  # by this stop: a queue that waits for its user goes on waiting
                print("%d pictures or clips wait in the queue: it goes on by itself once the benchmark is over" % len(media["queue"]))
        call(config, "POST", "/api/engine/start", {"model_id": args.id})
        status = wait_state(config, ("ready", "failed", "stopped"), config["engine_start_timeout_s"])
        if status["engine"]["state"] != "ready":
            raise CliError("the engine did not become ready: %s" % status["engine"].get("error"))
    job = call(config, "POST", "/api/bench", {"suite": args.suite})[1]["job"]
    while job["state"] == "running":
        time.sleep(2.0)
        job = call(config, "GET", "/api/bench/job")[1]["job"]
        print("  %d/%d %s" % (job["progress"]["done"], job["progress"]["total"], job["progress"]["workload"] or ""))
    if job["state"] != "done":
        raise CliError("benchmark failed: %s" % job.get("error"))
    for workload in job["record"]["workloads"]:
        summary = workload["summary"]
        print("%-12s decode tok/s %s | TTFT ms %s"
              % (workload["name"], _dist(summary["decode_tok_s"]), _dist(summary["ttft_ms"])))
    for problem in job["record"]["exceptions"]:
        print("exception: %s" % problem)
    return 0


def cmd_calibrate(config: dict, args) -> int:
    body = {"model_id": args.id, "start": not args.no_start, "force": args.force}
    if args.engine:
        body["engines"] = args.engine
    job = call(config, "POST", "/api/calibrate", body)[1]["job"]
    width = max(len(name) for name in matrix.ENGINES)  # the longest engine name, so that the states line up
    shown = {}
    while True:
        for step in job["engines"]:
            if shown.get(step["engine"]) != step["state"]:
                shown[step["engine"]] = step["state"]
                detail = ("%.1f tok/s" % step["decode_tok_s"] if step["decode_tok_s"] is not None
                          else step["error"] or "")
                print("  %-*s %s %s" % (width, step["engine"], step["state"], detail))
        if job["state"] != "running":
            break
        time.sleep(2.0)
        job = call(config, "GET", "/api/calibrate/job")[1]["job"]
    if job["state"] != "done":
        raise CliError("calibration failed: %s" % job.get("error"))
    print("fastest: %s" % (job["choice"] or "no engine ran"))
    if not job["choice"]:  # an engine that failed is not tried again until it is asked for
        print("  the engines' own words: %s\n  to try again: scripts/firemine calibrate %s --force" % (os.path.join(config["state_dir"], "logs"), args.id))
    return 0 if job["choice"] else 1


def cmd_opencode(app: httpd.App, args) -> int:
    path = args.file or opencode.default_path()
    entry = opencode.provider_entry(app.config, app.models(), app.supervisor.status()["model_id"])
    if args.print:
        print(json.dumps({"provider": {opencode.PROVIDER: entry}}, indent=2))
        return 0
    opencode.install(path, entry)
    print("%s: provider %s, %d model(s), %s" % (path, opencode.PROVIDER, len(entry["models"]),
                                                 entry["options"]["baseURL"]))
    return 0


def _claude_setup(config: dict, args) -> tuple:
    """The registered model Claude Code runs on and the environment that points it at the launcher."""
    models = call(config, "GET", "/api/opencode")[1]["entry"]["models"]
    model = args.model
    if model is None:
        named = config_module.brain(config)
        if named and named not in models:
            print("firemine: claude_code.model %s is not a runnable registered model" % named, file=sys.stderr)
        status = call(config, "GET", "/api/status")[1]["engine"]
        model = opencode.default_model(config, models, status["model_id"] if status["state"] == "ready" else None)
    if model is None or model not in models:
        raise CliError("no runnable registered model %r (see `firemine models`)" % model)
    host = "127.0.0.1" if config["host"] in ("0.0.0.0", "::", "") else config["host"]
    return model, opencode.claude_code_process_environment("http://%s:%d" % (host, config["port"]), model,
                                                           config.get("api_key") or "firemine",
                                                           models[model]["limit"]["context"])


def cmd_claude(config: dict, args) -> int:
    """Replace this process with Claude Code pointed at the launcher, as the Control Center's button starts it. It works
    from any terminal, for example over ssh: `ssh -t PC firemine claude`."""
    model, env = _claude_setup(config, args)
    if args.no_memory:
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    program = opencode.find_claude_code(config)
    if not program or not shutil.which(program):
        raise CliError("Claude Code is not installed (npm install -g @anthropic-ai/claude-code)")
    rest = args.claude_args[1:] if args.claude_args[:1] == ["--"] else args.claude_args
    print("firemine: Claude Code on %s" % model, file=sys.stderr)
    skip = bool((config.get("claude_code") or {}).get("skip_permissions")) and not args.no_skip_permissions
    os.execvpe(program, [program, *opencode.claude_code_arguments(skip), *rest], env)


def _dist(values) -> str:
    if not values:
        return "-"
    return "median %s (p10 %s, p90 %s, n=%d)" % (values["median"], values["p10"], values["p90"], values["n"])


# ------------------------------------------------------------ serve

@contextlib.contextmanager
def gpu_lock(state_dir: str, gpu: int):
    """One launcher (and so one engine) per GPU; held for the launcher's lifetime."""
    run_dir = os.path.join(state_dir, "run")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "gpu%d.lock" % gpu), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise CliError("another firemine launcher already drives GPU %d (lock %s)" % (gpu, lock.name)) from None
        yield


def _stop_on_signal(signum, frame):
    raise SystemExit(128 + signum)


# What `serve` says first of a file of the data folder that it finds cut and puts the last good copy of in its place.
CUT_DATA = {"registry.json": "L'elenco dei modelli era rovinato", "bench.json": "Le misure di velocità erano rovinate", "calibration.json": "Le prove dei motori erano rovinate"}


def recover(files: dict) -> list:
    """`jsonstore.recover` for each of `files` (its path: the first words of what is said of it): the items of `App.recovered`, each said on the error output too. Only the launcher does it, when it starts: a
    command could run beside a launcher that is about to write the file."""
    items = []
    for path, words in files.items():
        found = jsonstore.recover(path)
        if found:
            copied = time.strftime("%d/%m alle %H:%M", time.localtime(found["copy_at"]))
            items.append({**found, "at": time.time(), "says": "%s: uso la copia del %s. Il file rovinato è %s." % (words, copied, found["broken"])})
            print("firemine: %s" % items[-1]["says"], file=sys.stderr, flush=True)
    return items


def cmd_serve(config: dict, args, recovered: list) -> int:
    config_module.check_bind(config)
    stopping = threading.Event()
    with gpu_lock(config["state_dir"], config["gpu"]):
        data = {os.path.join(config["data_dir"], name): words for name, words in CUT_DATA.items()}
        recovered = recovered + recover(data)
        supervisor = Supervisor(config["state_dir"], config["engine_start_timeout_s"], config["engine_stop_grace_s"],
                                engine_slice=launcher_slice(config["port"]))
        note = supervisor.reap_stale()
        if note:
            print("firemine: %s" % note, file=sys.stderr)
        app = local_app(config)
        app.supervisor = supervisor
        supervisor.on_ready = app.health.remember
        app.restore_reservation()  # before the first request can load a model beside the holder's work
        for problem in app.engine_problems().values():  # looked at here, so that no request waits for it
            print("firemine: %s" % problem["text"], file=sys.stderr)
        # from here on a stop (SIGTERM, Ctrl-C) goes through the `finally`, which closes the media queue first
        signal.signal(signal.SIGTERM, _stop_on_signal)
        server = None
        try:
            # bound before the queue is taken up: a launcher that cannot have its port starts no job's load before it exits
            try:
                server = httpd.make_server(app, config["host"], config["port"], quiet=not args.verbose)
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                raise CliError("another program uses port %d: give firemine another one with %s, and start it again" % (config["port"], another_port(config["port"]))) from None
            app.recovered = recovered
            for path in (config["config_file"], *data):
                # one that was edited by hand is the good one now that the launcher has started from it. Under its lock: a program
                # that writes the file meanwhile makes a newer copy, which this one must not replace
                with contextlib.suppress(OSError), open(path + ".lock", "a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    jsonstore.keep_good(path)
            app.media.resume()  # the pictures and clips that waited, or ran, when the launcher before this one stopped
            print("firemine Control Center: http://%s:%d/" % ("127.0.0.1" if config["host"] in ("0.0.0.0", "::")
                                                              else config["host"], config["port"]), flush=True)
            threading.Thread(target=app.start_claude_web, name="claude-web-start", daemon=True).start()
            threading.Thread(target=keep_trying, args=(config["state_dir"], stopping), name="notices", daemon=True).start()  # what no desktop could show
            threading.Thread(target=app.keep_telling, args=(stopping,), name="alarms", daemon=True).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stopping.set()
            # before the engine stops: the job it serves stays in queue.json as running, and no other job starts
            app.media.close()
            app.calibrator.cancel()  # the engine it measures ends now because the launcher does, and must not be recorded as one that does not run
            app.stop_claude_web()
            app.remote.stop()
            supervisor.shutdown()
            if server is not None:
                server.server_close()
    return 0


# ------------------------------------------------------------ main

LOCAL = {"classify": cmd_classify, "add": cmd_add, "remove": cmd_remove, "models": cmd_models, "matrix": cmd_matrix,
         "engine-env": cmd_engine_env, "opencode": cmd_opencode, "report": cmd_report}
REMOTE = {"start": cmd_start, "bench": cmd_bench, "calibrate": cmd_calibrate, "claude": cmd_claude}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = os.path.abspath(args.config or config_module.default_config_file())
        recovered = recover({settings: "Le impostazioni erano rovinate"}) if args.command == "serve" else []
        config = load_config(args)
        if args.command == "serve":
            return cmd_serve(config, args, recovered)
        if args.command in LOCAL:
            return LOCAL[args.command](local_app(config), args)
        if args.command in REMOTE:
            return REMOTE[args.command](config, args)
        if args.command == "stop":
            stopped = call(config, "POST", "/api/engine/stop", {"hold_queue": True})[1]  # a person wants the card
            _print_status({**call(config, "GET", "/api/status")[1], "engine": stopped})
            if stopped.get("queue_held"):
                print("the queue of pictures and clips waits: it goes on with Riprendi on the Immagini or Video page")
        else:
            _print_status(call(config, "GET", "/api/status")[1])
        return 0
    except httpd.ApiError as error:
        print("firemine: %s (%s)" % (error.message, error.code), file=sys.stderr)
        return 2
    except classify.Rejection as error:
        print("firemine: %s (%s)" % (error.message, error.code), file=sys.stderr)
        return 2
    except (CliError, config_module.ConfigError, opencode.OpencodeError, OSError, ValueError) as error:
        print("firemine: %s" % error, file=sys.stderr)
        return 1
