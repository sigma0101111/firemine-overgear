"""Tests of `overgear.flags`: the switches of an engine that no start option, no knob and no table of refused flags covers.

The help texts in `fixtures/flags/` are the real ones, each saved once from the program of this machine with every GPU hidden (`HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
GGML_VK_VISIBLE_DEVICES=`, 20 seconds at most, no model): `llama-next-hip.help.txt` from `build-llama-next/hip/bin/llama-server --help` (llama.cpp b13448), `llama-hip.help.txt` from
`build-llama/vulkan/bin/llama-server --help` (the pinned llama.cpp with firemine's patches) and `strata-nemochonk.help.txt` from `build-strata-nemochonk/strata-nemochonk --help`
(strata-nemochonk 0.1.84 prints its text on standard error). A test starts no real program: where the command runs one, it is a script of the test that prints a fixture.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import unittest
from unittest import mock

from firemine.engines import strata_nemochonk
from overgear import arms, cli, flags, fsio, knobs, paths
from overgear.campaign import Campaign

from .documents import flat, section

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "flags")


def fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, "%s.help.txt" % name), encoding="utf-8") as handle:
        return handle.read()


def config(root: str = "/stand-in", **sections) -> dict:
    """The launcher's configuration with every program under `root`: the second llama.cpp (the expert cache of its own) and the pinned one (the early cache the matrix does not plan), and
    strata-nemochonk. `sections` replaces a whole section (`llama`, `strata_nemochonk`)."""
    base = {"state_dir": root + "/state", "rocm_path": "/opt/rocm", "gpu": 0,
            "strata": {"exe": root + "/strata", "python": root + "/python", "root": root + "/strata-root", "profile_dir": root + "/profiles", "tuning_dir": root + "/tuning"},
            "strata_nemochonk": {"exe": root + "/strata-nemochonk", "python": root + "/python", "root": root + "/nemochonk-root", "kv_type": "q4_0", "extra_args": []},
            "llama": {"llama-next-hip": {"server_bin": root + "/llama-next/llama-server", "kv_type": "q4_0", "patched": False, "moe_cache": True, "defer_to": ["llama-hip"]},
                      "llama-hip": {"server_bin": root + "/llama/llama-server", "kv_type": "q4_0", "patched": True, "moe_cache": False}}}
    return {**base, **sections}


def one_of(found: dict, key: str, flag: str) -> dict | None:
    """The entry of `found[key]` that has `flag`, or None."""
    return next((option for option in found[key] if flag in option["flags"]), None)


def where(found: dict, flag: str) -> list:
    """The sets (`used`, `refused`, `by_knob`, `unused`) that hold an option with `flag`."""
    return [key for key in (flags.USED, flags.REFUSED, flags.BY_KNOB, flags.UNUSED) if one_of(found, key, flag)]


class ParseTest(unittest.TestCase):
    def test_llama_cpps_options_are_found_with_their_text(self):
        found = {option["flags"][-1]: option for option in flags.parse_help(fixture("llama-next-hip"))}
        mode = found["--load-mode"]
        self.assertEqual((mode["flags"], mode["argument"]), (["-lm", "--load-mode"], "MODE"))
        self.assertTrue(mode["help"].startswith("model loading mode (default: auto)"))
        cache = found["--moe-cache-mib"]
        self.assertEqual((cache["flags"], cache["argument"]), (["--moe-cache-mib"], "N"))
        self.assertIn("GPU cache size in MiB for the MoE experts kept in the CPU", cache["help"])

    def test_the_arguments_of_llama_cpp_are_read_whole(self):
        found = {option["flags"][-1]: option for option in flags.parse_help(fixture("llama-next-hip"))}
        self.assertEqual(found["--flash-attn"]["argument"], "[on|off|auto]")
        self.assertEqual(found["--cpu-strict"]["argument"], "<0|1>")
        self.assertEqual(found["--rope-scaling"]["argument"], "{none,linear,yarn}")
        self.assertEqual(found["--cpu-range"]["argument"], "lo-hi")
        self.assertEqual(found["--no-perf"]["flags"], ["--perf", "--no-perf"])
        self.assertIsNone(found["--no-perf"]["argument"])
        self.assertEqual(found["--usage"]["flags"], ["-h", "--help", "--usage"])
        self.assertEqual(found["--usage"]["help"], "print usage and exit")

    def test_an_option_whose_argument_fills_the_column_has_its_help_on_the_next_lines(self):
        found = {option["flags"][-1]: option for option in flags.parse_help(fixture("llama-next-hip"))}
        pattern = found["--override-tensor"]
        self.assertEqual(pattern["flags"], ["-ot", "--override-tensor"])
        self.assertTrue(pattern["argument"].startswith("<tensor name pattern>=<buffer type>"))
        self.assertTrue(pattern["help"].startswith("override tensor buffer type"), pattern["help"])

    def test_the_lines_of_a_help_that_goes_on_are_joined_and_the_next_option_is_not_among_them(self):
        found = {option["flags"][-1]: option for option in flags.parse_help(fixture("llama-next-hip"))}
        self.assertTrue(found["--threads-batch"]["help"].endswith("(default: same as --threads)"))
        self.assertNotIn("--ctx-size", found["--cpu-strict-batch"]["help"])

    def test_every_option_of_each_text_is_found_once(self):
        """Counted another way: the lines that begin an option of the layout of each text."""
        for name, margin in (("llama-next-hip", r"-{1,2}[A-Za-z]"), ("llama-hip", r"-{1,2}[A-Za-z]"), ("strata-nemochonk", r"  -{1,2}[A-Za-z]")):
            with self.subTest(name):
                text = fixture(name)
                expected = len(re.findall(r"^%s" % margin, text, flags=re.M))
                found = flags.parse_help(text)
                self.assertEqual(len(found), expected)
                self.assertGreater(expected, 40)
                self.assertEqual(len({tuple(option["flags"]) for option in found}), expected)

    def test_strata_nemochonks_options_are_found_with_their_text(self):
        found = {option["flags"][0]: option for option in flags.parse_help(fixture("strata-nemochonk"))}
        promote = found["--promote"]
        self.assertEqual((promote["flags"], promote["argument"]), (["--promote"], "N"))
        self.assertEqual(promote["help"], "Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)")
        self.assertEqual(found["--kv"]["argument"], "bf16|q8_0|q4_0")
        self.assertIsNone(found["--bench"]["argument"])
        self.assertEqual(found["--bench"]["help"], "Run official pp/tg benchmark sweep")

    def test_a_help_that_goes_on_in_strata_is_joined_and_its_usage_lines_are_no_options(self):
        found = {option["flags"][0]: option for option in flags.parse_help(fixture("strata-nemochonk"))}
        self.assertIn("a segment that cannot be captured runs as before", found["--cuda-graph"]["help"])
        self.assertTrue(found["--cuda-graph"]["help"].startswith("Decode / verify (T <= 6)"))
        self.assertNotIn("strata-nemochonk", found)
        self.assertNotIn("--info", found)  # a usage line (`strata-nemochonk --info --model DIR`) names flags and is not an option

    def test_a_header_a_blank_line_and_a_usage_line_end_an_option(self):
        text = "----- one -----\n\n-a, --alpha N                           the first\n                                        goes on\n\n                                        stray text\n--beta\n----- two -----\n                                        orphan\n"
        self.assertEqual(flags.parse_help(text), [{"flags": ["-a", "--alpha"], "argument": "N", "help": "the first goes on"}, {"flags": ["--beta"], "argument": None, "help": ""}])

    def test_a_text_with_no_option_gives_none(self):
        self.assertEqual(flags.parse_help("usage: nothing here\n\nA number, -1, is no flag.\n"), [])


class WordsTest(unittest.TestCase):
    def test_the_words_of_what_matters_are_found_in_the_flags_and_the_text(self):
        found = flags.words_of(["--moe-cache-mib"], "GPU cache size in MiB for the MoE experts kept in the CPU")
        self.assertEqual(found, ["cache", "expert", "moe"])
        self.assertEqual(flags.words_of(["--threads-http"], "number of threads used to process HTTP requests"), ["thread"])
        self.assertEqual(flags.words_of(["-b", "--batch-size"], "logical maximum batch size"), ["batch"])

    def test_a_word_matches_as_a_whole_word_with_the_endings_it_takes(self):
        self.assertEqual(flags.words_of(["--x"], "pinned memory, loading, drafting with speculative decoding; kv"), ["pin", "load", "kv", "spec", "draft"])
        self.assertEqual(flags.words_of(["--x"], "a specific mapping of the opinion"), [])  # `spec`, `pin`, `mmap` are not parts of other words

    def test_the_list_is_the_one_of_the_design(self):
        self.assertEqual(flags.WORDS, ("cache", "expert", "moe", "thread", "batch", "chunk", "pin", "mmap", "load", "kv", "spec", "draft"))


class UnusedTest(unittest.TestCase):
    def test_the_expert_cache_of_a_build_whose_adapter_never_wrote_it_is_listed(self):
        """The pinned llama.cpp has `--moe-cache-mib` and `--moe-cache-cpu-share` in its help and its adapter refuses the options (no `moe_cache`): nothing writes them."""
        found = flags.unused("llama-hip", config(), fixture("llama-hip"))
        for flag in ("--moe-cache-mib", "--moe-cache-cpu-share"):
            with self.subTest(flag):
                self.assertEqual(where(found, flag), [flags.UNUSED])
        option = one_of(found, flags.UNUSED, "--moe-cache-mib")
        self.assertEqual((option["argument"], option["words"]), ("N", ["cache", "expert", "moe"]))
        self.assertIn("GPU cache size in MiB", option["help"])
        self.assertTrue(any("moe_cache_mib" in note for note in found["notes"]))

    def test_with_the_adapter_of_a_build_that_has_the_cache_the_same_flag_is_used(self):
        found = flags.unused("llama-next-hip", config(), fixture("llama-next-hip"))
        for flag in ("--moe-cache-mib", "--moe-cache-cpu-share", "--load-mode", "--threads"):
            with self.subTest(flag):
                self.assertEqual(where(found, flag), [flags.USED])
        self.assertEqual(one_of(found, flags.USED, "-lm")["why"], "the adapter writes -lm, --load-mode")

    def test_the_flags_of_the_start_options_and_their_aliases_are_used(self):
        """Each option of the help is one set whichever of its spellings the adapter writes: `-ctk`'s long form, `-ngl`'s two, `-tb`, which follows `-t` and is no option of its own."""
        found = flags.unused("llama-next-hip", config(), fixture("llama-next-hip"))
        for flag in ("--ctx-size", "--ubatch-size", "--gpu-layers", "--n-gpu-layers", "--n-cpu-moe", "--no-repack", "--spec-type", "--spec-draft-n-max", "--spec-draft-n-ubatch", "--cache-ram",
                     "--flash-attn", "--cache-type-k", "--cache-type-k-draft", "--model-draft", "--gpu-layers-draft", "--threads-batch", "--model", "--alias", "--jinja"):
            with self.subTest(flag):
                self.assertEqual(where(found, flag), [flags.USED])

    def test_a_flag_that_a_knob_names_is_not_unused(self):
        found = flags.unused("strata-nemochonk", config(), fixture("strata-nemochonk"))
        self.assertEqual(where(found, "--promote"), [flags.BY_KNOB])
        self.assertEqual(one_of(found, flags.BY_KNOB, "--promote")["why"], "knob promote")
        self.assertNotIn("--promote", [flag for option in found[flags.UNUSED] for flag in option["flags"]])
        llama = flags.unused("llama-next-hip", config(), fixture("llama-next-hip"))
        self.assertEqual(where(llama, "--poll"), [flags.BY_KNOB])
        self.assertEqual(one_of(llama, flags.BY_KNOB, "--cpu-range")["why"], "knob cpu_pin")

    def test_a_flag_the_configuration_passes_is_used_whatever_a_knob_says(self):
        """The user's configuration holds `--promote 8` in the engine's `extra_args`: the launcher writes it."""
        sections = {"strata_nemochonk": {**config()["strata_nemochonk"], "extra_args": ["--promote", "8"]}}
        found = flags.unused("strata-nemochonk", config(**sections), fixture("strata-nemochonk"))
        self.assertEqual(where(found, "--promote"), [flags.USED])

    def test_a_refused_flag_is_listed_as_refused(self):
        found = flags.unused("strata-nemochonk", config(), fixture("strata-nemochonk"))
        self.assertEqual(where(found, "--mmproj"), [flags.REFUSED])
        self.assertEqual(one_of(found, flags.REFUSED, "--mmproj")["why"], strata_nemochonk.REFUSED_FLAGS["--mmproj"])
        self.assertEqual(where(found, "--gpus"), [flags.REFUSED])  # the table of the Strata engines, which this engine is held to as well
        self.assertEqual(one_of(found, flags.REFUSED, "--gpus")["why"], arms.REFUSED_STRATA_FLAGS["--gpus"])
        llama = flags.unused("llama-next-hip", config(), fixture("llama-next-hip"))
        self.assertEqual(where(llama, "--rope-scale"), [flags.REFUSED])
        self.assertEqual(where(llama, "--hf-repo"), [flags.REFUSED])  # an entry of the table that ends in `*`
        self.assertEqual(where(llama, "--moe-cache-fit"), [flags.REFUSED])

    def test_what_the_adapter_writes_of_strata_nemochonk_is_used(self):
        found = flags.unused("strata-nemochonk", config(), fixture("strata-nemochonk"))
        for flag in ("--cpu-threads", "--chunk", "--mtp-depth", "--mtp", "--ctx", "--kv", "--vram-reserve-gb", "--expert-profile", "--model"):
            with self.subTest(flag):
                self.assertEqual(where(found, flag), [flags.USED])

    def test_what_nothing_covers_is_listed_with_the_engines_own_words(self):
        found = flags.unused("strata-nemochonk", config(), fixture("strata-nemochonk"))
        unused = {option["flags"][0]: option for option in found[flags.UNUSED]}
        for flag in ("--overlap", "--mtp-adaptive", "--vram-experts-gb", "--temp"):
            self.assertIn(flag, unused)
        self.assertEqual(unused["--vram-experts-gb"]["words"], ["cache", "expert"])
        self.assertEqual(unused["--vram-experts-gb"]["help"], "Cap VRAM expert cache per GPU in GiB (-1 = auto fill)")

    def test_every_option_is_in_one_set_and_the_counts_add_up(self):
        for engine, name in (("llama-next-hip", "llama-next-hip"), ("llama-hip", "llama-hip"), ("strata-nemochonk", "strata-nemochonk")):
            with self.subTest(engine):
                found = flags.unused(engine, config(), fixture(name))
                self.assertEqual(sum(len(found[key]) for key in (flags.USED, flags.REFUSED, flags.BY_KNOB, flags.UNUSED)), found["options"])
                every = [tuple(option["flags"]) for key in (flags.USED, flags.REFUSED, flags.BY_KNOB, flags.UNUSED) for option in found[key]]
                self.assertEqual(len(set(every)), len(every))
                self.assertEqual(found["options"], len(flags.parse_help(fixture(name))))
                self.assertEqual((found["engine"], found["binary"]), (engine, flags.binary_of(flags.adapter_of(engine, config()))))
                json.dumps(found)  # the file is JSON

    def test_the_other_engines_of_the_catalog_are_listed_too(self):
        """strata-q4 and strata-inkling: the adapter is asked for its command line over a stand-in model in a directory of its own, with no file of the machine."""
        sections = {"strata_q4": {"exe": "/stand-in/strata", "python": "/stand-in/python", "root": "/stand-in/q4-root"},
                    "strata_inkling": {"exe": "/stand-in/strata-inkling", "python": "/stand-in/python", "root": "/stand-in/inkling-root"}}
        text = ("Options:\n  --max-context N     the context\n  --spec N            the verify window\n  --draft MODE        drafting\n  --adapt-swaps N     swaps\n"
                "  --pcie-mode M       pcie\n  --no-such-flag      none\n")
        q4 = flags.unused("strata-q4", config(**sections), text)
        self.assertEqual(q4["options"], 6)
        self.assertEqual([where(q4, flag) for flag in ("--max-context", "--spec", "--adapt-swaps", "--pcie-mode", "--no-such-flag", "--draft")],
                         [[flags.USED], [flags.USED], [flags.USED], [flags.BY_KNOB], [flags.UNUSED], [flags.UNUSED]])  # the server writes `--draft`, not the adapter
        inkling = flags.unused("strata-inkling", config(**sections), text)
        self.assertEqual([where(inkling, flag) for flag in ("--max-context", "--draft", "--spec")], [[flags.USED], [flags.USED], [flags.UNUSED]])

    def test_an_engine_the_configuration_lacks_is_a_sentence(self):
        with self.assertRaisesRegex(flags.FlagsError, "has no section for strata-q4 \\(strata_q4\\)"):
            flags.unused("strata-q4", config(), "--x N  text\n")
        with self.assertRaisesRegex(flags.FlagsError, "has no section for llama-vulkan \\(llama.llama-vulkan\\)"):
            flags.unused("llama-vulkan", config(), "--x N  text\n")
        with self.assertRaisesRegex(flags.FlagsError, "the switches of llama-vulkan, .* only"):
            flags.unused("comfyui", config(), "--x N  text\n")
        with self.assertRaisesRegex(flags.FlagsError, "cannot make the engines' adapters"):
            flags.unused("llama-hip", {"state_dir": "/s"}, "--x N  text\n")

    def test_a_help_with_no_option_is_a_sentence(self):
        with self.assertRaisesRegex(flags.FlagsError, "lists no option"):
            flags.unused("llama-hip", config(), "usage: llama-server [options]\n")


class FakeProgram(unittest.TestCase):
    """A program of the test that stands for an engine: a script that prints a fixture, or what the test says."""

    def setUp(self):
        self.scratch = tempfile.mkdtemp(prefix="flags-test-")
        self.addCleanup(shutil.rmtree, self.scratch, ignore_errors=True)
        cache = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.scratch, "xdg")})
        cache.start()
        self.addCleanup(cache.stop)

    def program(self, name: str, body: str) -> str:
        path = os.path.join(self.scratch, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\n" + body)
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    def printer(self, name: str, text_name: str, stream: str = "") -> str:
        """A program whose `--help` prints the fixture, on standard output or (`stream` is `>&2`) on standard error."""
        return self.program(name, "cat %s %s\n" % (os.path.join(FIXTURES, "%s.help.txt" % text_name), stream))

    def run_cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()


class HelpTextTest(FakeProgram):
    def test_the_program_is_started_with_every_gpu_hidden_and_its_two_streams_are_read(self):
        path = self.program("engine", 'echo "  --seen N  hip=$HIP_VISIBLE_DEVICES rocr=$ROCR_VISIBLE_DEVICES vk=[${GGML_VK_VISIBLE_DEVICES-unset}]"\necho "  --on-stderr N  second" >&2\n')
        with mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "0", "GGML_VK_VISIBLE_DEVICES": "0"}):
            text = flags.help_text(path)
        self.assertIn("hip=-1 rocr=-1 vk=[]", text)
        self.assertEqual([option["flags"] for option in flags.parse_help(text)], [["--seen"], ["--on-stderr"]])

    def test_it_is_asked_for_help_and_nothing_else(self):
        path = self.program("engine", 'echo "  --argv N  $*"\n')
        self.assertIn("--argv N  --help", flags.help_text(path))

    def test_a_program_that_is_missing_is_a_sentence(self):
        with self.assertRaisesRegex(flags.FlagsError, "cannot run /no/such/engine --help: No such file or directory"):
            flags.help_text("/no/such/engine")

    def test_a_program_that_prints_nothing_is_a_sentence(self):
        with self.assertRaisesRegex(flags.FlagsError, "printed nothing \\(exit code 3\\)"):
            flags.help_text(self.program("engine", "exit 3\n"))

    def test_what_the_loader_says_of_a_program_that_lacks_a_library_is_no_help(self):
        """Read as one, it names no option at all: `improve` refused a cure for good with it, and the numerics called an engine built without a patch that it has."""
        said = "engine: error while loading shared libraries: libvulkan.so.1: cannot open shared object file: No such file or directory"
        with self.assertRaisesRegex(flags.FlagsError, "^cannot run .*/engine --help: %s$" % said):
            flags.help_text(self.program("engine", "echo '%s' >&2\nexit 127\n" % said))

    def test_a_program_that_does_not_end_is_stopped_and_named(self):
        with mock.patch.object(flags, "HELP_TIMEOUT_S", 0.3):
            with self.assertRaisesRegex(flags.FlagsError, "did not end within"):
                flags.help_text(self.program("engine", "exec sleep 30\n"))

    def test_the_timeout_is_twenty_seconds(self):
        self.assertEqual(flags.HELP_TIMEOUT_S, 20)
        self.assertEqual(flags.HIDDEN_GPUS, {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "GGML_VK_VISIBLE_DEVICES": ""})


class CommandTest(FakeProgram):
    def setUp(self):
        super().setUp()
        engine = self.printer("llama-server", "llama-next-hip")
        nemochonk = self.printer("strata-nemochonk", "strata-nemochonk", ">&2")  # strata-nemochonk's help is on standard error
        self.cfg = config(llama={"llama-next-hip": {"server_bin": engine, "kv_type": "q4_0", "patched": False, "moe_cache": True}},
                          strata_nemochonk={**config()["strata_nemochonk"], "exe": nemochonk})
        patch = mock.patch.object(flags.firemine_config, "load", lambda: self.cfg)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_files_are_written_in_the_lab_and_the_command_says_what_it_found(self):
        code, out, err = self.run_cli("flags", "llama-next-hip")
        self.assertEqual((code, err), (0, ""))
        json_path = os.path.join(paths.lab_root(), "flags", "llama-next-hip", "FLAGS.json")
        markdown_path = os.path.join(paths.lab_root(), "flags", "llama-next-hip", "FLAGS.md")
        self.assertIn("file: %s" % json_path, out)
        self.assertIn("file: %s" % markdown_path, out)
        with open(json_path, encoding="utf-8") as handle:
            found = json.load(handle)
        self.assertEqual((found["engine"], found["options"], found["binary"]), ("llama-next-hip", len(flags.parse_help(fixture("llama-next-hip"))), self.cfg["llama"]["llama-next-hip"]["server_bin"]))
        self.assertEqual(where(found, "--moe-cache-mib"), [flags.USED])
        self.assertTrue(any(option["words"] for option in found[flags.UNUSED]))
        self.assertIn("%d unused" % len(found[flags.UNUSED]), out)

    def test_flags_md_lists_the_options_with_a_word_first_and_what_covers_the_rest(self):
        self.run_cli("flags", "strata-nemochonk")
        with open(os.path.join(paths.lab_root(), "flags", "strata-nemochonk", "FLAGS.md"), encoding="utf-8") as handle:
            text = handle.read()
        self.assertTrue(text.startswith("# Switches of strata-nemochonk that nothing uses\n"))
        unused = text[text.index("## Unused"):text.index("## Refused to an arm")]
        rows = [row for row in unused.splitlines() if row.startswith("| `")]
        self.assertTrue(rows[0].startswith("| `--vram-experts-gb` | F | cache, expert |"), rows[0])  # the most words first: two, the first of those in the help's order
        with_words = [bool(row.split(" | ")[2].strip()) for row in rows]
        self.assertEqual(with_words, sorted(with_words, reverse=True))  # every option with a word comes before every option with none
        self.assertIn("## Written by a knob", text)
        self.assertIn("| `--promote` |", text)
        self.assertIn("| `--mmproj` |", text)
        self.assertIn("(%s)" % ", ".join(flags.WORDS), text)
        self.assertIn("- `unused`, 15: none of these, and 4 of them have a word", text)

    def test_with_a_campaign_the_files_are_in_its_dossier(self):
        model = os.path.join(self.scratch, "m1.gguf")
        with open(model, "wb") as handle:
            handle.write(b"gguf")
        campaign = Campaign.create(paths.campaign_root(), model, "Q8_0", 4096, "m1")
        code, out, err = self.run_cli("flags", "llama-next-hip", "--campaign", "m1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(flags.files_of("llama-next-hip", campaign), (os.path.join(campaign.dir, "engines", "flags", "llama-next-hip", "FLAGS.json"),
                                                                       os.path.join(campaign.dir, "engines", "flags", "llama-next-hip", "FLAGS.md")))
        for path in flags.files_of("llama-next-hip", campaign):
            self.assertTrue(os.path.isfile(path), path)
            self.assertIn("file: %s" % path, out)
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "flags")))

    def test_a_campaign_that_does_not_exist_is_a_sentence(self):
        code, out, err = self.run_cli("flags", "llama-next-hip", "--campaign", "nobody")
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("overgear: "), err)
        self.assertEqual(len(err.strip().splitlines()), 1)

    def test_a_binary_that_is_missing_is_a_sentence_and_no_traceback(self):
        self.cfg["llama"]["llama-next-hip"]["server_bin"] = os.path.join(self.scratch, "not-built", "llama-server")
        code, out, err = self.run_cli("flags", "llama-next-hip")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: cannot run %s --help: No such file or directory\n" % self.cfg["llama"]["llama-next-hip"]["server_bin"])
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "flags")))

    def test_an_engine_the_configuration_lacks_is_a_sentence(self):
        code, out, err = self.run_cli("flags", "strata-q4")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("has no section for strata-q4", err)

    def test_an_engine_of_no_catalog_is_a_sentence_that_names_the_engines_that_have_one(self):
        code, out, err = self.run_cli("flags", "comfyui")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: overgear lists the switches of %s only (the engines of the knob catalog), not of 'comfyui'\n" % ", ".join(knobs.ENGINES))

    def test_the_files_made_for_a_campaign_are_found_again_and_a_missing_one_says_which_command_makes_it(self):
        model = os.path.join(self.scratch, "m2.gguf")
        with open(model, "wb") as handle:
            handle.write(b"gguf")
        campaign = Campaign.create(paths.campaign_root(), model, "Q8_0", 4096, "m2")
        missing = flags.of_campaign(campaign, "llama-next-hip")
        self.assertEqual((missing["file"], missing["unused"]), (None, None))
        self.assertIn("`scripts/overgear flags llama-next-hip --campaign m2` makes it", missing["error"])
        self.assertEqual(flags.sentence("llama-next-hip", missing), "llama-next-hip: the options of its --help that nothing uses were not listed: " + missing["error"])
        made = flags.for_campaign(campaign, "llama-next-hip", self.cfg)
        self.assertEqual(made, flags.of_campaign(campaign, "llama-next-hip"))
        self.assertEqual((made["error"], made["file"]), (None, flags.files_of("llama-next-hip", campaign)[1]))
        self.assertEqual(made["options"], len(flags.parse_help(fixture("llama-next-hip"))))
        self.assertGreater(made["unused"], made["words"])
        self.assertGreater(made["words"], 0)
        self.assertEqual(flags.sentence("llama-next-hip", made), "llama-next-hip: %d of the %d options of its --help are written by no start option, no knob and no table of refused flags, "
                         "%d of them with a word of what matters on this machine: see %s" % (made["unused"], made["options"], made["words"], made["file"]))
        fsio.write_text(flags.files_of("llama-next-hip", campaign)[0], "{not json")
        broken = flags.of_campaign(campaign, "llama-next-hip")
        self.assertIsNone(broken["file"])
        self.assertIn("scripts/overgear flags llama-next-hip --campaign m2", broken["error"])
        self.assertIn("cannot be read", broken["error"])

    def test_for_a_campaign_an_engine_that_cannot_be_listed_is_a_record_with_the_reason(self):
        model = os.path.join(self.scratch, "m3.gguf")
        with open(model, "wb") as handle:
            handle.write(b"gguf")
        campaign = Campaign.create(paths.campaign_root(), model, "Q8_0", 4096, "m3")
        self.cfg["llama"]["llama-next-hip"]["server_bin"] = "/no/such/llama-server"
        made = flags.for_campaign(campaign, "llama-next-hip", self.cfg)
        self.assertEqual((made["file"], made["options"], made["unused"], made["words"]), (None, None, None, None))
        self.assertEqual(made["error"], "cannot run /no/such/llama-server --help: No such file or directory")
        self.assertEqual(flags.for_campaign(campaign, "llama-vulkan", self.cfg)["error"], "the launcher's configuration has no section for llama-vulkan (llama.llama-vulkan)")


class CatalogTest(unittest.TestCase):
    def test_the_flags_of_the_knobs_are_read_from_extra_argv_and_from_the_patches_extra_args(self):
        found = flags.knob_flags("strata-nemochonk")
        self.assertEqual(found, {"--promote": ["promote"], "--elastic": ["elastic"], "--kv-init": ["elastic"], "--expert-heat": ["expert_heat"], "--mtp-min-p": ["mtp_min_p"], "--lookup": ["lookup"],
                                 "--cuda-graph": ["cuda_graph"]})
        llama = flags.knob_flags("llama-next-hip")
        self.assertEqual(llama["--spec-draft-p-min"], ["p_min"])
        self.assertEqual({flag: llama[flag] for flag in ("-Cr", "--cpu-strict", "--poll")}, {"-Cr": ["cpu_pin"], "--cpu-strict": ["cpu_pin"], "--poll": ["poll"]})
        self.assertNotIn("0-15", llama)  # a value is not a flag

    def test_the_catalog_of_an_engine_is_the_knobs_that_list_it(self):
        with mock.patch.object(knobs, "load", lambda engine=None: [{"id": "k", "engines": ["x"], "values": [{"name": "v", "change": {"extra_argv": ["--a=1", "-b", "2"]}}]}]):
            self.assertEqual(flags.knob_flags("llama-hip"), {"--a": ["k"], "-b": ["k"]})


class DocsTest(unittest.TestCase):
    """REFERENCE.md explains the files and the command (the headings of every command are held by test_docs.py)."""

    def test_every_key_of_flags_json_is_explained_under_its_heading(self):
        found = flags.unused("llama-hip", config(), fixture("llama-hip"))
        told = section("REFERENCE.md", "FLAGS.json")
        keys = set(found) | set(found[flags.USED][0]) | set(found[flags.UNUSED][0])
        self.assertEqual(sorted(key for key in keys if "`%s`" % key not in told), [])
        self.assertIn("flags/<engine>/", told)

    def test_the_command_says_what_it_runs_where_it_writes_and_how_it_ends(self):
        told = flat(section("REFERENCE.md", "overgear flags"))
        for words in ("scripts/overgear flags <engine> [--campaign <slug>]", "`HIP_VISIBLE_DEVICES=-1`", "`ROCR_VISIBLE_DEVICES=-1`", "`GGML_VK_VISIBLE_DEVICES=`", "20 seconds",
                      "loads no model", "`<lab root>/flags/<engine>/`", "`engines/flags/<engine>/`", "`FLAGS.json` and `FLAGS.md`", "Exit code 0", "`used`", "`refused`", "`by_knob`", "`unused`",
                      "arms.REFUSED_LLAMA_FLAGS", "arms.OPTION_FLAGS", "judges nothing"):
            self.assertIn(words, told)
        for word in flags.WORDS:
            self.assertIn("`%s`" % word, told)
        self.assertIn(str(flags.HELP_TIMEOUT_S), told)

    def test_the_engines_and_the_screen_say_that_they_name_the_count_and_the_file(self):
        engines = flat(section("REFERENCE.md", "overgear engines"))
        self.assertIn("`engines/flags/<engine>/FLAGS.json` and `FLAGS.md`", engines)
        self.assertIn("`## Switches that nothing uses`", engines)
        screen = flat(section("REFERENCE.md", "overgear screen-report"))
        self.assertIn("`## Switches of the engine that nothing uses`", screen)


if __name__ == "__main__":
    unittest.main()
