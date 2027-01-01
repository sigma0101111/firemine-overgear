"""overgear.drivers: the command line, the environment and the directory of a code job's headless Claude Code session.

Nothing starts here: `session` only builds what a runner would start. The configuration is a real `firemine.config.load` of a file in a
temporary directory (never the user's), with a registry that holds one model, the brain."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from firemine import cli, config as firemine_config, opencode
from firemine.registry import Registry
from overgear import drivers, paths, trees

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BRAIN = "brain-q8"
SECOND = "second-q4"
CLAUDE = "/opt/fake/claude"
PROMPT = "Read TASK.md and do what it says.\nThen stop."
TREE = "/lab/code/c1/tree"
LAUNCHER_ENVIRONMENT = {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8080", "ANTHROPIC_AUTH_TOKEN": "firemine", "ANTHROPIC_MODEL": BRAIN,
                        "ANTHROPIC_DEFAULT_OPUS_MODEL": BRAIN, "ANTHROPIC_DEFAULT_SONNET_MODEL": BRAIN,
                        "ANTHROPIC_DEFAULT_HAIKU_MODEL": BRAIN, "ANTHROPIC_SMALL_FAST_MODEL": BRAIN,
                        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "1048576", "ANTHROPIC_API_KEY": "sk-from-the-owner"}
# What the parent Claude Code session, and a `firemine claude` session under it, put in the environment of what they start.
PARENT_SESSION = {"CLAUDECODE": "1", "CLAUDE_CODE_CHILD_SESSION": "1", "CLAUDE_CODE_SESSION_ID": "9f1c", "CLAUDE_CODE_SESSION_ATTENDED": "1",
                  "CLAUDE_CODE_ENTRYPOINT": "cli", "CLAUDE_CODE_MESSAGING_SOCKET": "/run/user/1000/claude.sock",
                  "CLAUDE_CODE_MESSAGING_TOKEN": "t0k", "CLAUDE_PID": "4242", "CLAUDE_EFFORT": "high", "CLAUDE_AGENT_SDK_VERSION": "0.2",
                  "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_ATTRIBUTION_HEADER": "0"}
# What the real Claude needs to sign in and to pick its provider.
CLAUDE_ACCOUNT = {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-of-the-owner", "CLAUDE_CODE_USE_BEDROCK": "1", "CLAUDE_CODE_USE_VERTEX": "0"}


LAB = "/lab"  # the lab root of the session tests: `paths.lab_root` is patched to it, so that the answers of an exam are at `/lab/variants`


def allowed_tools(tree: str, code_id: str) -> str:
    job = os.path.dirname(tree)
    return ("--allowedTools=Read(/%s/**),Grep(/%s/**),Glob(/%s/**),Edit(/%s/**),Edit(/%s/OVERGEAR_DONE.md),Bash(%s/scripts/overgear code build %s),"
            "Bash(%s/scripts/overgear code diff %s)" % (job, job, job, tree, job, REPO, code_id, REPO, code_id))


def disallowed_tools(tree: str = TREE) -> str:
    """What both drivers deny: the subagents (`firemine claude`'s own flag, kept), reading this repository and the exams' answers' variants, `git` (the
    worktrees share one object store, whose `git log --all` shows the commit that holds an answer) and the worktree's own `.git` link file. There is no
    `Write` rule anywhere: Claude Code applies an `Edit` rule to every tool that edits a file, and ignores a `Write` rule (it says so on stderr)."""
    return ("--disallowedTools=Agent,Workflow,Read(/%s/**),Read(/%s/variants/**),Bash(git:*),Edit(/%s/.git)"
            % (REPO, LAB, tree))


class DriversBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        patch = mock.patch.dict(os.environ)  # the file below decides, never this shell's FIREMINE_*
        patch.start()
        self.addCleanup(patch.stop)
        for name in [name for name in os.environ if name.startswith("FIREMINE_")]:
            del os.environ[name]
        os.environ["FIREMINE_NOTICES"] = "off"  # gone with the others above: a test shows no notice on the desktop
        self.config_file = os.path.join(scratch.name, "config.json")
        self.data_dir = os.path.join(scratch.name, "data")
        self.write_config({})
        self.add_model(BRAIN, "/m/brain.gguf")

    def add_model(self, model_id: str, path: str) -> None:
        Registry(self.data_dir).add({"id": model_id, "name": model_id, "path": path, "files": [path]})

    def installed(self, model_id: str) -> str:
        """Registers `model_id` with a file of its own that is on the disk, and returns the file's path."""
        path = os.path.join(self.data_dir, model_id + ".gguf")
        with open(path, "wb") as stream:
            stream.write(b"GGUF")
        self.add_model(model_id, path)
        return path

    def write_config(self, sections: dict) -> None:
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump({"data_dir": self.data_dir, "state_dir": os.path.join(self.data_dir, "state"), **sections}, stream)
        self.config = firemine_config.load(file_path=self.config_file)


class OrderAndLimitsTest(DriversBase):
    def test_default_order_and_limits(self):
        self.assertEqual(drivers.KINDS, ("port", "patch", "fix", "overgear-fix"))
        self.assertEqual(drivers.MAX_TURNS, {"port": 60, "fix": 120, "patch": 120, "overgear-fix": 120})
        self.assertEqual(drivers.ATTEMPTS, 3)
        self.assertEqual(drivers.DEFAULT_ORDER, ("local",))
        self.assertEqual(drivers.DEFAULT_CLAUDE_ATTEMPTS, 2)
        for kind in drivers.KINDS:
            self.assertEqual(drivers.order(kind, self.config), ["local"])
        self.assertEqual(drivers.claude_attempts(self.config), 2)

    def test_the_second_driver_needs_its_model_named(self):
        """It has no default: who lists the driver says which model it runs on. With the default order nothing asks for one."""
        words = 'name the model that the driver claude runs on in config["overgear"]["claude_model"], or take the driver out of config["overgear"]["drivers"]'
        installed = {"claude_code": {"model": BRAIN, "bin": CLAUDE}}
        for unnamed in ({}, {"claude_model": None}):
            self.write_config({**installed, "overgear": {"drivers": {"patch": ["local", "claude"]}, **unnamed}})
            self.assertEqual(drivers.order("patch", self.config), ["local", "claude"])
            for ask in (lambda: drivers.claude_model(self.config), lambda: drivers.session("claude", "patch", PROMPT, TREE, "c1", self.config)):
                with self.subTest(unnamed=unnamed):
                    with self.assertRaises(drivers.DriverError) as raised:
                        ask()
                    self.assertEqual(str(raised.exception), words)
        self.write_config(installed)
        with mock.patch.object(drivers, "claude_model", side_effect=AssertionError("asked for")):
            for kind in drivers.KINDS:
                for driver in drivers.order(kind, self.config):
                    self.assertEqual(drivers.session(driver, kind, PROMPT, TREE, "c1", self.config)[0][1:4], ["claude", "--model", BRAIN])

    def test_configured_order(self):
        self.write_config({"overgear": {"drivers": {"patch": ["claude"], "fix": ["claude", "local"]},
                                        "claude_model": "opus", "claude_attempts": 5}})
        self.assertEqual(drivers.order("patch", self.config), ["claude"])
        self.assertEqual(drivers.order("fix", self.config), ["claude", "local"])
        self.assertEqual(drivers.order("port", self.config), ["local"])  # a kind the file does not name keeps the default
        self.assertEqual(drivers.claude_model(self.config), "opus")
        self.assertEqual(drivers.claude_attempts(self.config), 5)

    def test_the_order_is_a_list_of_its_own(self):
        order = drivers.order("port", self.config)
        order.append("claude")
        self.assertEqual(drivers.order("port", self.config), ["local"])

    def test_unknown_driver_refused(self):
        for bad in (["local", "gpt"], ["Local"], [], "local", ["local", "local"], [None], None):
            self.write_config({"overgear": {"drivers": {"port": bad}}})
            with self.assertRaises(drivers.DriverError, msg=repr(bad)):
                drivers.order("port", self.config)
        self.write_config({"overgear": {"drivers": ["local"]}})
        with self.assertRaises(drivers.DriverError):
            drivers.order("port", self.config)

    def test_the_refusal_names_the_drivers_there_are(self):
        self.write_config({"overgear": {"drivers": {"port": ["gpt"]}}})
        with self.assertRaisesRegex(drivers.DriverError, r"'gpt'.*local.*claude"):
            drivers.order("port", self.config)

    def test_unknown_kind_refused_in_the_call_and_in_the_file(self):
        with self.assertRaisesRegex(drivers.DriverError, "unknown kind 'port2'"):
            drivers.order("port2", self.config)
        self.write_config({"overgear": {"drivers": {"pach": ["claude"]}}})  # a typo would silently keep the default order
        with self.assertRaisesRegex(drivers.DriverError, "pach"):
            drivers.order("port", self.config)

    def test_one_driver_for_the_jobs_of_a_command(self):
        """`only`: the `drivers` of each job and the `claude_attempts` of the batch for a command that is told to use one driver (`--driver`): `local` leaves
        Claude no attempt, `claude` as many as there are jobs (the attempts of Claude are one pool for the batch, as `exams start` has them), none given
        leaves the configuration's order and cap."""
        self.assertEqual(drivers.only(None, 3), (None, None))
        self.assertEqual(drivers.only("local", 3), (["local"], 0))
        self.assertEqual(drivers.only("claude", 3), (["claude"], 3))
        for bad in ("gpt", "Local", "", ["local"]):
            with self.assertRaisesRegex(drivers.DriverError, r"unknown driver .*local.*claude"):
                drivers.only(bad, 3)

    def test_bad_claude_model_and_attempts_refused(self):
        for bad in ("", "  ", 3, None, ["sonnet"]):
            self.write_config({"overgear": {"claude_model": bad}})
            with self.assertRaises(drivers.DriverError, msg=repr(bad)):
                drivers.claude_model(self.config)
        for bad in (0, -1, True, 1.5, "2", None):
            self.write_config({"overgear": {"claude_attempts": bad}})
            with self.assertRaises(drivers.DriverError, msg=repr(bad)):
                drivers.claude_attempts(self.config)
        self.write_config({"overgear": "sonnet"})
        with self.assertRaises(drivers.DriverError):
            drivers.claude_model(self.config)


class BrainTest(DriversBase):
    def test_brain_required(self):
        with self.assertRaisesRegex(drivers.DriverError, "no brain: set claude_code.model"):
            drivers.brain(self.config)
        for bad in ("", "   ", 7, ["x"]):
            self.write_config({"claude_code": {"model": bad}})
            with self.assertRaisesRegex(drivers.DriverError, "no brain: set claude_code.model", msg=repr(bad)):
                drivers.brain(self.config)

    def test_brain_must_be_a_registered_id(self):
        self.write_config({"claude_code": {"model": "nobody-q4"}})
        with self.assertRaisesRegex(drivers.DriverError, r"no brain: set claude_code.model.*'nobody-q4'"):
            drivers.brain(self.config)

    def test_brain_is_the_registered_id_of_the_config(self):
        self.write_config({"claude_code": {"model": BRAIN}})
        self.assertEqual(drivers.brain(self.config), BRAIN)


class LocalModelsTest(DriversBase):
    """`local_models`: the registered model that the `local` driver runs on for one kind of job, in the place of `claude_code.model`."""

    def setUp(self):
        super().setUp()
        self.second = self.installed(SECOND)

    def configure(self, **section) -> None:
        self.write_config({"claude_code": {"model": BRAIN}, "overgear": section})

    def test_a_kind_runs_on_its_own_local_model(self):
        self.configure(local_models={"patch": SECOND})
        self.assertEqual({kind: drivers.brain(self.config, kind) for kind in drivers.KINDS}, {kind: SECOND if kind == "patch" else BRAIN for kind in drivers.KINDS})
        self.assertEqual(drivers.brain(self.config), BRAIN)  # with no kind: the brain, whatever the kinds have
        for given, model in (({}, SECOND), ({"model": BRAIN}, BRAIN)):  # the kind's own, or the one that the caller names
            argv, _env, _cwd = drivers.session("local", "patch", PROMPT, TREE, "c1", self.config, **given)
            self.assertEqual(argv[1:4], ["claude", "--model", model])
        with mock.patch.object(drivers, "KINDS", (*drivers.KINDS, "a-later-kind")):  # whatever the kinds are
            self.configure(local_models={"a-later-kind": SECOND})
            self.assertEqual((drivers.brain(self.config, "a-later-kind"), drivers.brain(self.config, "patch")), (SECOND, BRAIN))

    def test_a_kind_with_its_own_model_needs_no_brain(self):
        self.write_config({"overgear": {"local_models": {"patch": SECOND}}})
        self.assertEqual(drivers.brain(self.config, "patch"), SECOND)
        with self.assertRaisesRegex(drivers.DriverError, "no brain: set claude_code.model"):
            drivers.brain(self.config, "port")

    def test_a_local_model_that_is_gone_falls_back_to_the_brain(self):
        """The user deletes a model's file, and `local_models` still names it: the registry keeps the entry, with an `error` once it has looked at the file again."""
        self.add_model("never-there", "/m/never-there.gguf")  # its file is not on the disk, and the registry has no error for it
        broken = self.installed("broken")
        with open(broken, "ab") as stream:  # the registry reads a changed file again, and this is no model
            stream.write(b"what is not a model")
        os.unlink(self.installed("deleted"))
        self.assertTrue(drivers.startable(self.config, SECOND))
        for gone, registered, error in (("nobody-q4", False, False), ("never-there", True, False), ("broken", True, True), ("deleted", True, True), (None, False, False)):
            with self.subTest(gone=gone):
                self.configure(local_models={"patch": gone})
                self.assertFalse(drivers.startable(self.config, gone))
                self.assertEqual(drivers.brain(self.config, "patch"), BRAIN)
                entry = Registry(self.data_dir).get(gone)
                self.assertEqual((entry is not None, bool(entry and entry["error"])), (registered, error))
        self.assertTrue(os.path.isfile(broken))

    def test_local_models_that_are_no_object_or_name_an_unknown_kind_are_refused(self):
        for bad in (SECOND, [SECOND], 7, True, False):
            with self.subTest(bad=bad):
                self.configure(local_models=bad)
                with self.assertRaisesRegex(drivers.DriverError, r'^config\["overgear"\]\["local_models"\] is .*, not an object that maps a kind to a model id$'):
                    drivers.brain(self.config, "patch")
        self.configure(local_models={"patch": SECOND, "pach": SECOND})  # a typo would silently keep the brain
        with self.assertRaisesRegex(drivers.DriverError, r"local_models.* names the unknown kind 'pach'; the kinds are port, patch, fix"):
            drivers.brain(self.config, "port")
        self.configure(local_models=None)
        self.assertEqual(drivers.brain(self.config, "patch"), BRAIN)
        with self.assertRaisesRegex(drivers.DriverError, "unknown kind 'port2'"):
            drivers.brain(self.config, "port2")

    def test_the_models_of_the_kinds_are_read_with_no_job(self):
        """What a batch asks before it does anything: the refusals are the ones above, and a model that is gone is none."""
        for given, found in ((None, {}), ({}, {}), ({"patch": SECOND, "fix": "nobody-q4"}, {"patch": SECOND, "fix": "nobody-q4"})):
            self.configure(local_models=given)
            self.assertEqual(drivers.local_models(self.config), found)
        drivers.local_models(self.config)["patch"] = BRAIN  # a copy
        self.assertEqual(drivers.brain(self.config, "patch"), SECOND)
        self.configure(local_models={"pach": SECOND})
        with self.assertRaisesRegex(drivers.DriverError, r"local_models.* names the unknown kind 'pach'"):
            drivers.local_models(self.config)

    def test_with_brain_drops_the_other_models_options(self):
        self.configure(local_models={"port": BRAIN}, brain_options={"drafter": "dflash2"}, drivers={"patch": ["local"]}, claude_attempts=5)
        before = json.dumps(self.config)
        other = drivers.with_brain(self.config, SECOND)
        self.assertEqual({drivers.brain(other, kind) for kind in (None, *drivers.KINDS)}, {SECOND})
        self.assertIsNone(drivers.brain_options(other))  # they are the options of the model that `claude_code.model` names
        self.assertEqual(firemine_config.brain(other), SECOND)  # the launcher's own reader looks into the configuration's file, which names the other
        self.assertEqual((drivers.order("patch", other), drivers.claude_attempts(other), other["data_dir"]), (["local"], 5, self.data_dir))  # the rest is the user's
        same = drivers.with_brain(self.config, BRAIN)
        self.assertEqual({drivers.brain(same, kind) for kind in drivers.KINDS}, {BRAIN})
        self.assertEqual(drivers.brain_options(same), {"drafter": "dflash2"})
        self.assertEqual(json.dumps(self.config), before)
        self.write_config({})  # a configuration that says nothing of a brain or of overgear
        self.assertEqual(drivers.brain(drivers.with_brain(self.config, SECOND), "patch"), SECOND)


class BrainOptionsTest(DriversBase):
    """`brain_options`: the start options of overgear's own brain, `config["overgear"]["brain_options"]`; the launcher checks what they say."""

    def test_no_options_are_none(self):
        self.assertIsNone(drivers.brain_options(self.config))
        self.write_config({"overgear": {}})
        self.assertIsNone(drivers.brain_options(self.config))
        self.write_config({"overgear": {"claude_model": "opus"}})
        self.assertIsNone(drivers.brain_options(self.config))

    def test_the_options_are_the_configurations_object(self):
        self.write_config({"overgear": {"brain_options": {"drafter": "dflash2", "max_context": 524288}}})
        self.assertEqual(drivers.brain_options(self.config), {"drafter": "dflash2", "max_context": 524288})

    def test_the_options_are_a_copy(self):
        self.write_config({"overgear": {"brain_options": {"drafter": "dflash2"}}})
        drivers.brain_options(self.config)["drafter"] = "mtp"
        self.assertEqual(drivers.brain_options(self.config), {"drafter": "dflash2"})

    def test_an_empty_object_is_no_options_of_its_own(self):
        self.write_config({"overgear": {"brain_options": {}}})
        self.assertEqual(drivers.brain_options(self.config), {})

    def test_what_is_not_an_object_is_refused(self):
        for bad in ("dflash2", ["drafter"], 7, True, False):
            with self.subTest(bad=bad):
                self.write_config({"overgear": {"brain_options": bad}})
                with self.assertRaisesRegex(drivers.DriverError, r'config\["overgear"\]\["brain_options"\] is .*: it must be an object of the launcher\'s start options'):
                    drivers.brain_options(self.config)

    def test_a_null_is_no_options(self):
        self.write_config({"overgear": {"brain_options": None}})
        self.assertIsNone(drivers.brain_options(self.config))

    def test_an_overgear_section_that_is_not_an_object_is_refused_as_for_every_key(self):
        self.write_config({"overgear": "dflash2"})
        with self.assertRaisesRegex(drivers.DriverError, "not an object"):
            drivers.brain_options(self.config)


class SessionTest(DriversBase):
    def setUp(self):
        super().setUp()
        self.write_config({"claude_code": {"model": BRAIN, "bin": CLAUDE, "skip_permissions": True}, "overgear": {"claude_model": "sonnet"}})
        self.assertEqual(drivers.brain(self.config), BRAIN)
        patch = mock.patch.object(paths, "lab_root", return_value=LAB)
        patch.start()
        self.addCleanup(patch.stop)

    def session(self, driver="local", kind="port", tree=TREE, code_id="c1", prompt=PROMPT):
        return drivers.session(driver, kind, prompt, tree, code_id, self.config)

    def test_local_session_argv(self):
        argv, env, cwd = self.session("local", "port")
        self.assertEqual(argv, [os.path.join(REPO, "scripts", "firemine"), "claude", "--model", BRAIN, "--no-skip-permissions", "--no-memory", "--",
                                "--permission-mode=dontAsk", allowed_tools(TREE, "c1"), disallowed_tools(), "-p", PROMPT, "--max-turns", "60"])
        self.assertEqual(cwd, "/lab/code/c1")
        self.assertIsInstance(env, dict)

    def test_claude_session_argv(self):
        argv, env, cwd = self.session("claude", "patch")
        self.assertEqual(argv, [CLAUDE, "--model", "sonnet", "--strict-mcp-config", "--setting-sources", "project,local",
                                disallowed_tools(), "--permission-mode=dontAsk", allowed_tools(TREE, "c1"), "-p", PROMPT,
                                "--max-turns", "120"])
        self.assertEqual(cwd, "/lab/code/c1")

    def test_a_local_session_has_no_memory_folder(self):
        """The folder of a session's memory is named after the job's directory and stands in the system text: with it no two jobs' prompts begin alike, and the engine reads 12,000 tokens again for each."""
        for kind in ("port", drivers.OWN_KIND):
            argv, _env, _cwd = self.session("local", kind)
            args = cli.build_parser().parse_args(argv[1:])  # as `firemine claude` reads it: its own option, and not one of Claude Code's after `--`
            self.assertTrue(args.no_memory)
            self.assertNotIn("--no-memory", args.claude_args)

    def test_the_claude_driver_is_unchanged(self):
        """Claude's own service keeps a prompt's start by itself, and its sessions are as they were."""
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}):
            argv, env, _cwd = self.session("claude", "patch")
        self.assertNotIn("--no-memory", argv)
        self.assertNotIn("CLAUDE_CODE_DISABLE_AUTO_MEMORY", env)

    def test_the_claude_session_runs_on_the_configured_model(self):
        self.write_config({"claude_code": {"bin": CLAUDE}, "overgear": {"claude_model": "opus"}})
        for given, model in (({}, "opus"), ({"model": "haiku"}, "haiku")):  # the configured one, or the one that the caller names: what it writes down is what runs
            argv, _env, _cwd = drivers.session("claude", "port", PROMPT, TREE, "c1", self.config, **given)
            self.assertEqual(argv[argv.index("--model") + 1], model)

    def test_the_turns_follow_the_kind(self):
        for kind, turns in (("port", "60"), ("fix", "120"), ("patch", "120")):
            for driver in drivers.DRIVERS:
                argv, _env, _cwd = self.session(driver, kind)
                self.assertEqual(argv[-2:], ["--max-turns", turns], (driver, kind))
                self.assertEqual(argv[-4:-2], ["-p", PROMPT])

    def test_the_kind_has_its_turns_and_its_order(self):
        """A change to firemine itself is a kind like the others: its drivers are the ones that the table names for it, and it has the turns of new code. (That every attempt of it is of its kind is
        `test_code`'s.)"""
        self.assertEqual(drivers.OWN_KIND, "overgear-fix")
        self.assertEqual(drivers.order(drivers.OWN_KIND, self.config), ["local"])
        self.write_config({"claude_code": {"model": BRAIN, "bin": CLAUDE}, "overgear": {"drivers": {"overgear-fix": ["claude"]}, "claude_model": "sonnet"}})
        self.assertEqual(drivers.order(drivers.OWN_KIND, self.config), ["claude"])
        self.assertEqual(drivers.order("patch", self.config), ["local"])
        for driver in drivers.DRIVERS:
            argv, _env, _cwd = self.session(driver, drivers.OWN_KIND)
            self.assertEqual(argv[-2:], ["--max-turns", "120"], driver)

    def test_every_session_is_confined_by_the_mode_and_never_skips_permissions(self):
        for driver in drivers.DRIVERS:
            argv, _env, _cwd = self.session(driver)
            self.assertIn("--permission-mode=dontAsk", argv)
            self.assertNotIn("--dangerously-skip-permissions", argv)
            self.assertEqual(sum(1 for arg in argv if arg.startswith("--allowedTools=")), 1)
        local, _env, _cwd = self.session("local")
        self.assertIn("--no-skip-permissions", local)  # firemine claude adds the skip flag for the user's claude_code.skip_permissions
        self.assertLess(local.index("--no-skip-permissions"), local.index("--"))

    def test_claude_session_scrubs_the_launcher_environment(self):
        kept = {"PATH": "/usr/bin", "HOME": "/home/x", "XDG_CACHE_HOME": "/cache", "CLAUDE_CONFIG_DIR": "/home/x/.claude"}
        with mock.patch.dict(os.environ, {**LAUNCHER_ENVIRONMENT, **kept}):
            _argv, env, _cwd = self.session("claude")
        for name in LAUNCHER_ENVIRONMENT:
            self.assertNotIn(name, env)
        self.assertFalse([name for name in env if name.startswith("ANTHROPIC_")])
        self.assertNotIn("CLAUDE_CODE_MAX_CONTEXT_TOKENS", env)
        for name, value in kept.items():
            self.assertEqual(env[name], value)

    def test_claude_session_starts_clean_of_the_parent_claude_code_session(self):
        with mock.patch.dict(os.environ, {**LAUNCHER_ENVIRONMENT, **PARENT_SESSION, **CLAUDE_ACCOUNT, "PATH": "/usr/bin"}):
            _argv, env, _cwd = self.session("claude")
        for name in PARENT_SESSION:
            self.assertNotIn(name, env)
        self.assertEqual({name: env[name] for name in CLAUDE_ACCOUNT}, CLAUDE_ACCOUNT)  # the real Claude signs in and picks its provider
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_claude_session_has_the_long_timeouts_of_firemine_claude(self):
        reference = opencode.claude_code_process_environment("http://127.0.0.1:8080", BRAIN, "firemine", 1048576, env={})
        with mock.patch.dict(os.environ, {"BASH_DEFAULT_TIMEOUT_MS": "120000", "API_TIMEOUT_MS": "600000"}):
            _argv, env, _cwd = self.session("claude")
        for name in ("BASH_DEFAULT_TIMEOUT_MS", "BASH_MAX_TIMEOUT_MS", "API_TIMEOUT_MS"):
            self.assertEqual(env[name], reference[name], name)
            self.assertEqual(env[name], opencode.CLAUDE_CODE_LONG_TIMEOUT_MS, name)

    def test_local_session_scrubs_what_firemine_claude_sets_itself(self):
        kept = {"PATH": "/usr/bin", "HOME": "/home/x", "XDG_CACHE_HOME": "/cache"}
        with mock.patch.dict(os.environ, {**LAUNCHER_ENVIRONMENT, **kept}):
            _argv, env, _cwd = self.session("local")
        self.assertFalse([name for name in env if name.startswith("ANTHROPIC_")])
        for name, value in kept.items():
            self.assertEqual(env[name], value)

    def test_the_environment_is_a_copy(self):
        _argv, env, _cwd = self.session("claude")
        env["MARKER"] = "1"
        self.assertNotIn("MARKER", os.environ)

    def test_allowed_tools_are_absolute_and_confined(self):
        for driver in drivers.DRIVERS:
            argv, _env, _cwd = self.session(driver, tree="/lab/code/job-7/tree", code_id="job-7")
            listed = next(arg for arg in argv if arg.startswith("--allowedTools="))[len("--allowedTools="):].split(",")
            self.assertEqual(listed, ["Read(//lab/code/job-7/**)", "Grep(//lab/code/job-7/**)", "Glob(//lab/code/job-7/**)",
                                      "Edit(//lab/code/job-7/tree/**)", "Edit(//lab/code/job-7/OVERGEAR_DONE.md)",
                                      "Bash(%s/scripts/overgear code build job-7)" % REPO,
                                      "Bash(%s/scripts/overgear code diff job-7)" % REPO])
            # no tool that is not named, no Bash that is not those two exact commands, and nothing relative to a working directory
            for bare in ("Read", "Glob", "Grep", "Edit", "Write"):
                self.assertNotIn(bare, listed)  # a bare Read, Glob or Grep reaches the whole machine (`~/.cache/firemine`, the user's transcripts):
                #                                 only the path-scoped rules of the job are there
            for rule in listed:
                if rule.startswith(("Read(", "Grep(", "Glob(", "Edit(")):
                    self.assertTrue(rule.split("(", 1)[1].startswith("//"), rule)
                if rule.startswith("Bash("):
                    self.assertTrue(rule[len("Bash("):].startswith(os.path.join(REPO, "scripts", "overgear") + " code "), rule)
                    self.assertNotIn("*", rule)
            # Claude Code applies an `Edit` rule to every tool that edits a file and ignores a `Write` rule: there is none
            self.assertEqual([rule for rule in listed if rule.startswith("Write")], [])
            # the one file the session may edit outside the tree is the one it ends with, in the job's directory (the cwd): not in the diff
            self.assertEqual([rule for rule in listed if rule.startswith("Edit(")], ["Edit(//lab/code/job-7/tree/**)", "Edit(//lab/code/job-7/OVERGEAR_DONE.md)"])
            # the search tools are confined to the job's directory, as `Read` is
            self.assertEqual([rule for rule in listed if rule.startswith(("Grep", "Glob"))], ["Grep(//lab/code/job-7/**)", "Glob(//lab/code/job-7/**)"])
            self.assertTrue(os.path.isabs(REPO))

    def test_a_session_reads_its_job_and_nothing_of_the_repository_or_of_the_answers(self):
        for driver in drivers.DRIVERS:
            argv, _env, _cwd = self.session(driver, tree="/lab/code/job-7/tree", code_id="job-7")
            allowed = next(arg for arg in argv if arg.startswith("--allowedTools="))[len("--allowedTools="):].split(",")
            denied = [arg for arg in argv if arg.startswith("--disallowedTools=")]
            self.assertEqual(len(denied), 1, driver)  # one flag: a second would replace the first or be added to it, depending on the program
            rules = denied[0][len("--disallowedTools="):].split(",")
            self.assertEqual(rules, list(opencode.NO_SUBAGENTS[0][len("--disallowedTools="):].split(",")) +
                             ["Read(/%s/**)" % REPO, "Read(//lab/variants/**)", "Bash(git:*)", "Edit(//lab/code/job-7/tree/.git)"], driver)
            self.assertFalse([rule for rule in rules if rule.startswith("Write")], driver)
            self.assertEqual([rule for rule in allowed if rule.startswith("Read")], ["Read(//lab/code/job-7/**)"])
            for rule in rules:
                if rule.startswith("Read("):
                    self.assertTrue(rule[len("Read("):].startswith("//"), rule)  # absolute, as every other rule
                    self.assertTrue(rule.endswith("/**)"), rule)

    def test_the_subagents_stay_denied_in_both_drivers(self):
        for driver in drivers.DRIVERS:
            argv, _env, _cwd = self.session(driver)
            denied = next(arg for arg in argv if arg.startswith("--disallowedTools="))[len("--disallowedTools="):].split(",")
            self.assertEqual(denied[:2], ["Agent", "Workflow"], driver)

    def test_the_claude_drivers_flags_are_the_launchers_but_for_the_merged_denial(self):
        argv, _env, _cwd = self.session("claude")
        flags = opencode.claude_code_flags()
        merged = [arg for arg in flags if arg.startswith("--disallowedTools=")]
        self.assertEqual(merged, opencode.NO_SUBAGENTS)
        start = argv.index(flags[0])
        self.assertEqual([arg for arg in argv[start:start + len(flags)] if not arg.startswith("--disallowedTools=")],
                         [arg for arg in flags if not arg.startswith("--disallowedTools=")])

    def test_a_lab_root_that_would_change_a_rule_is_refused(self):
        for lab in ("/lab,x", "/lab/*", "/lab/a)b", "/lab\n"):
            with mock.patch.object(paths, "lab_root", return_value=lab):
                for driver in drivers.DRIVERS:
                    with self.assertRaises(drivers.DriverError, msg=(lab, driver)):
                        self.session(driver)

    def test_the_tree_is_normalized_and_its_parent_is_the_cwd(self):
        argv, _env, cwd = self.session("local", tree="/lab/code/c1/tree/")
        self.assertEqual(cwd, "/lab/code/c1")
        listed = next(arg for arg in argv if arg.startswith("--allowedTools="))
        self.assertIn("Edit(//lab/code/c1/tree/**)", listed)
        self.assertIn("Edit(//lab/code/c1/OVERGEAR_DONE.md)", listed)
        self.assertIn("Grep(//lab/code/c1/**),Glob(//lab/code/c1/**)", listed)
        self.assertIn("Read(//lab/code/c1/**)", listed)
        denied = next(arg for arg in argv if arg.startswith("--disallowedTools="))
        self.assertTrue(denied.endswith("Bash(git:*),Edit(//lab/code/c1/tree/.git)"), denied)  # the normalized tree, not the one with the slash

    def test_no_session_runs_git_or_touches_its_worktrees_link(self):
        for driver in drivers.DRIVERS:
            argv, _env, _cwd = self.session(driver, tree="/lab/code/job-7/tree", code_id="job-7")
            allowed = next(arg for arg in argv if arg.startswith("--allowedTools="))[len("--allowedTools="):].split(",")
            denied = next(arg for arg in argv if arg.startswith("--disallowedTools="))[len("--disallowedTools="):].split(",")
            self.assertIn("Bash(git:*)", denied, driver)  # the worktrees share one object store: `git log --all` lists the answer's commit
            self.assertIn("Edit(//lab/code/job-7/tree/.git)", denied, driver)
            self.assertEqual([rule for rule in allowed if rule.startswith("Bash(")],
                             ["Bash(%s/scripts/overgear code build job-7)" % REPO, "Bash(%s/scripts/overgear code diff job-7)" % REPO], driver)

    def test_unknown_driver_or_kind_refused(self):
        with self.assertRaisesRegex(drivers.DriverError, "unknown driver 'gpt'"):
            self.session("gpt")
        with self.assertRaisesRegex(drivers.DriverError, "unknown kind 'build'"):
            self.session("local", "build")

    def test_a_tree_that_is_not_absolute_is_refused(self):
        for tree in ("tree", "code/c1/tree", "./tree", "", "~/lab/tree"):
            with self.assertRaisesRegex(drivers.DriverError, "absolute", msg=repr(tree)):
                self.session("local", tree=tree)

    def test_a_tree_or_an_id_that_would_change_a_rule_is_refused(self):
        for tree in ("/lab/a,b/tree", "/lab/**/tree", "/lab/a)b/tree", "/lab/c?/tree", "/lab/c[1]/tree", "/lab/{a,b}/tree", "/lab/a\nb/tree",
                     "/"):
            with self.assertRaises(drivers.DriverError, msg=repr(tree)):
                self.session("claude", tree=tree)
        for code_id in ("", "c1 build", "c1,c2", "c*", "c1)", "c1\n", "../c1", "a/b"):
            with self.assertRaises(drivers.DriverError, msg=repr(code_id)):
                self.session("claude", code_id=code_id)

    def test_the_local_driver_needs_the_brain(self):
        self.write_config({"claude_code": {"bin": CLAUDE}, "overgear": {"claude_model": "sonnet"}})
        with self.assertRaisesRegex(drivers.DriverError, "no brain"):
            self.session("local")
        argv, _env, _cwd = self.session("claude")  # the Claude driver does not
        self.assertEqual(argv[0], CLAUDE)

    def test_the_claude_driver_needs_claude_code(self):
        self.write_config({"claude_code": {"model": BRAIN}})
        with mock.patch("overgear.drivers.opencode.find_claude_code", return_value=None):
            with self.assertRaisesRegex(drivers.DriverError, "Claude Code is not installed"):
                self.session("claude")
            self.session("local")  # firemine claude finds it itself

    def test_the_repository_is_the_one_of_the_trees_module(self):
        self.assertEqual(trees.REPO_ROOT, REPO)
        argv, _env, _cwd = self.session("local")
        self.assertTrue(os.path.isabs(argv[0]))
        self.assertTrue(os.path.isfile(argv[0]), argv[0])


if __name__ == "__main__":
    unittest.main()
