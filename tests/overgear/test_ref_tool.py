"""Static tests of `ref_tool` (`overgear/ref_tool/ref_tool.cpp`) and of its build script (`scripts/build-ref-tool.sh`).

No compiler, no GPU and no model: the source is read as text and the script runs in a copy of the repository's layout that holds
fake files, so only the script's own checks run. The real build and a smoke run are done by hand when the tool changes:
`scripts/build-ref-tool.sh all`, then a `--mode gen --dev cpu` run of a few tokens on a small model.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCE = os.path.join(REPO, "overgear", "ref_tool", "ref_tool.cpp")
SCRIPT = os.path.join(REPO, "scripts", "build-ref-tool.sh")

# the cache types of the K and V caches that --ctk and --ctv take
KV_TYPES = ("f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")


def read(path: str) -> str:
    with open(path, encoding="utf-8") as stream:
        return stream.read()


class SourceTest(unittest.TestCase):
    def setUp(self):
        self.source = read(SOURCE)

    def test_the_first_line_names_no_commit(self):
        """The first line held the commits of the two pins, so every bump had to change this file: a change of it makes every built tool old and every saved reference one to make again."""
        first = self.source.splitlines()[0]
        self.assertTrue(first.startswith("// ref_tool.cpp: teacher-forced logprobs and greedy continuations of a GGUF on llama.cpp"), first)
        self.assertNotRegex(first, r"\b(?:[0-9a-f]{7,40}|b[0-9]{4,6})\b")

    def test_it_parses_the_options_the_lab_tool_did_not_have(self):
        for flag in ("--ctk", "--ctv", "--fa", "--gpu-match"):
            self.assertIn('a == "%s"' % flag, self.source, flag)
        self.assertIn('dev != "cpu" && dev != "gpu"', self.source, "--dev takes cpu or gpu and nothing else")

    def test_nothing_of_the_vulkan_only_tool_is_left(self):
        for word in ("tokcheck", "--vk-match", "vk_match", '"vk"'):
            self.assertNotIn(word, self.source, word)

    def test_the_cache_types_are_the_eight_of_the_brief(self):
        for name in KV_TYPES:
            self.assertIn('"%s"' % name, self.source, name)
        for ggml_type in ("GGML_TYPE_F16", "GGML_TYPE_BF16", "GGML_TYPE_Q8_0", "GGML_TYPE_Q4_0", "GGML_TYPE_Q4_1", "GGML_TYPE_IQ4_NL",
                          "GGML_TYPE_Q5_0", "GGML_TYPE_Q5_1"):
            self.assertIn(ggml_type, self.source, ggml_type)
        self.assertRegex(self.source, r"cp\.type_k\s*=")
        self.assertRegex(self.source, r"cp\.type_v\s*=")

    def test_flash_attention_has_its_three_values(self):
        for value in ("LLAMA_FLASH_ATTN_TYPE_ENABLED", "LLAMA_FLASH_ATTN_TYPE_DISABLED", "LLAMA_FLASH_ATTN_TYPE_AUTO"):
            self.assertIn(value, self.source, value)
        self.assertRegex(self.source, r"cp\.flash_attn_type\s*=")

    def test_a_value_the_tool_does_not_know_is_exit_2(self):
        """An unknown cache type, flash-attention value, device or mode is the same mistake as an unknown option: exit 2."""
        for message in ("unknown %s", "unsupported cache type '%s'", "--fa takes on, off or auto", "--dev takes cpu or gpu",
                        "--mode takes gen, score or score1"):
            self.assertIn(message, self.source, message)
        self.assertGreaterEqual(len(re.findall(r"return 2;", self.source)), 5)

    def test_gen_stops_before_an_end_of_generation_token_and_does_not_write_it(self):
        gen = self.source[self.source.index('mode == "gen"'):self.source.index('mode == "score"')]
        self.assertIn("llama_vocab_is_eog(vocab, am)", gen)
        self.assertLess(gen.index("llama_vocab_is_eog"), gen.index("g.push_back"), "the token is checked before it is kept")
        self.assertRegex(gen, r"if \(llama_vocab_is_eog\(vocab, am\)\) break;")

    def test_the_row_format_and_the_exit_codes_are_the_lab_tools(self):
        self.assertIn('"%s\\t%d\\t%d\\t%.9f\\t%d\\t%.9f"', self.source)
        self.assertIn('"\\t%d:%.6f"', self.source)
        for code in ("return 3;", "return 4;", "return 5;", "return 6;"):
            self.assertIn(code, self.source, code)

    def test_the_usage_line_in_the_header_lists_every_option(self):
        header = "\n".join(line for line in self.source.splitlines()[:12] if line.startswith("//"))
        for flag in ("--model", "--dev cpu|gpu", "--gpu-match", "--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share", "--repack on|off", "--threads", "--ctx", "--ubatch", "--ctk", "--ctv",
                     "--fa on|off|auto", "--mode gen|score|score1", "--window", "--think OPEN,CLOSE", "--answer", "--thought T", "--in", "--out", "--topk"):
            self.assertIn(flag, header, flag)


class ExpertCacheTest(unittest.TestCase):
    """The user's third point of 2026-12-18: llama.cpp's expert cache moves the experts that are kept on the CPU (`--cpu-moe`) to the GPU, and ref_tool had no option for it, so
    a catalog arm with `--moe-cache-mib` was cleared without numerics. llama-server sets it in `common/arg.cpp` (`params.moe_cache_size = value * 1024 * 1024`,
    `params.moe_cache_cpu_share`) and `common_context_params_to_llama` (`cparams.moe_cache_size`, `cparams.moe_cache_cpu_share`): the two members of `llama_context_params`
    that both llama.cpp pins have in include/llama.h."""

    def setUp(self):
        self.source = read(SOURCE)

    def test_the_two_options_are_parsed_and_reach_the_context_parameters_as_llama_server_sets_them(self):
        self.assertIn('a == "--moe-cache-mib"', self.source)
        self.assertIn('a == "--moe-cache-cpu-share"', self.source)
        self.assertRegex(self.source, r"cp\.moe_cache_size\s*=\s*\(size_t\) moe_cache_mib \* 1024 \* 1024")  # MiB, as --moe-cache-mib is
        self.assertRegex(self.source, r"cp\.moe_cache_cpu_share\s*=\s*moe_cache_cpu_share")

    def test_a_cache_on_the_cpu_reference_is_a_usage_error_and_a_share_outside_zero_to_one_too(self):
        self.assertIn("the expert cache moves experts from the CPU to the GPU: --moe-cache-mib and --moe-cache-cpu-share need --dev gpu", self.source)
        self.assertIn("--moe-cache-mib is at least 0 and --moe-cache-cpu-share from 0 to 1", self.source)

    def test_the_cache_is_zero_unless_asked_so_a_run_without_the_options_is_the_libraries_own(self):
        self.assertRegex(self.source, r"int [^;]*moe_cache_mib = 0")
        self.assertRegex(self.source, r"moe_cache_cpu_share = 0\.0f")

    def test_both_pins_have_the_two_members_so_nothing_of_the_cache_is_guarded(self):
        """Both pins have them in `llama_context_params`. A pin that lacks `moe_cache_size` makes the source stop compiling: the use of the two members is then what to guard."""
        for family in ("llama.cpp-upstream", "llama.cpp-next"):  # llama.cpp-fm is the release of the second one
            header = os.path.join(os.path.expanduser("~"), ".cache", "firemine", family, "include", "llama.h")
            if not os.path.exists(header):
                self.skipTest("no checkout of %s" % family)
            with self.subTest(family):
                text = read(header)
                self.assertRegex(text, r"size_t\s+moe_cache_size;")
                self.assertRegex(text, r"float\s+moe_cache_cpu_share;")


class WindowAndThoughtTest(unittest.TestCase):
    """`--window` and `--think`: the verification batch of the drafts and the reference of a model that thinks whatever the request says."""

    def setUp(self):
        self.source = read(SOURCE)

    def test_the_window_feeds_the_continuation_w_tokens_at_a_time_with_the_logits_of_every_row(self):
        score1 = self.source[self.source.index('mode == "score1"'):self.source.index('fprintf(stderr, "[%d] %s P=%d done in')]
        self.assertIn("at += window", score1)
        self.assertIn("std::vector<char>(n, 1)", score1)  # logits on every row of a window
        self.assertIn("llama_get_logits_ith(c, (int) i)", score1)
        self.assertIn('--window takes a number of tokens, at least 1', self.source)
        self.assertIn('--window is for --mode score1', self.source)

    def test_a_window_of_one_is_the_old_token_by_token_decode(self):
        self.assertRegex(self.source, r"int [^;]*window = 1")

    def test_a_continuation_that_starts_with_the_opening_marker_goes_on_to_the_closing_one_and_then_the_answer(self):
        gen = self.source[self.source.index('mode == "gen"'):self.source.index('mode == "score"')]
        self.assertIn("g.size() == 1 && am == open_id", gen)
        self.assertIn("am == close_id", gen)
        self.assertRegex(gen, r"stop_at = std::min\(n_gen, \(int\) g\.size\(\) \+ answer_n\)")
        self.assertLess(gen.index("llama_vocab_is_eog"), gen.index("g.push_back"), "the end-of-generation check still comes first")
        self.assertIn("--think OPEN,CLOSE needs --answer N (at least 1) and --mode gen", self.source)
        self.assertIn("--answer goes with --think", self.source)

    def test_a_thought_that_reaches_its_limit_is_closed_by_the_tool(self):
        """In the duel nano3 (2026-12-18) the thought of 22 of the 24 prompts had not closed after 1024 tokens, and no answer of theirs was scored. With `--thought T` the token after T tokens of a
        thought is the closing marker, and the N tokens of the answer follow it as they follow a marker of the model's own."""
        gen = self.source[self.source.index('mode == "gen"'):self.source.index('mode == "score"')]
        self.assertRegex(gen, r"if \(thought_n > 0 && \(int\) g\.size\(\) == thought_n && g\[0\] == open_id && std::find\(g\.begin\(\), g\.end\(\), close_id\) == g\.end\(\)\) am = close_id;")
        closed = gen.index("am = close_id;")
        self.assertLess(gen.index("am = v;"), closed, "whatever the model would write")
        self.assertLess(closed, gen.index("llama_vocab_is_eog(vocab, am)"), "an end-of-generation token at the limit is no end: the marker takes its place")
        self.assertEqual((gen.count("g.push_back("), gen.count("decode({am}")), (1, 1), "the marker is kept and decoded where every token is")
        self.assertLess(closed, gen.index("g.push_back(am)"))
        self.assertLess(gen.index("am == close_id) stop_at = std::min(n_gen, (int) g.size() + answer_n)"), gen.index("decode({am}"), "the end is N tokens after the marker, whoever wrote it")

    def test_the_limit_goes_with_the_markers(self):
        self.assertIn('else if (a == "--thought") thought = nx();', self.source)
        self.assertRegex(self.source, r"int [^;]*thought_n = 0")  # without the option nothing changes
        for message in ("--thought goes with --think", "--thought takes a number of tokens, at least 1"):
            self.assertRegex(self.source, r'fprintf\(stderr, "%s\\n"\); return 2;' % message)

    def test_repacking_is_off_unless_asked(self):
        self.assertRegex(self.source, r"mp\.use_extra_bufts = repack == \"on\"")
        self.assertIn('std::string model, dev = "cpu", gpu_match = "7900", mode, in, out, ctk, ctv, fa = "auto", repack = "off"', self.source)
        self.assertIn("--repack takes on or off", self.source)


@unittest.skipUnless(shutil.which("g++"), "no g++")
class CompilesAgainstEachPinTest(unittest.TestCase):
    """The one source is compiled against the headers of each llama.cpp (`scripts/build-ref-tool.sh`: `llama`, `llama-next`, `llama-fm`), which differ in their structures. This is the
    compiler's syntax-only mode (no object, no library, no GPU) on the checkouts the build scripts fetch; a machine without them skips it."""

    CHECKOUTS = {"llama": "llama.cpp-upstream", "llama-next": "llama.cpp-next", "llama-fm": "llama.cpp-fm"}

    def test_the_source_compiles_against_the_headers_of_each_pin_with_no_warning(self):
        for family, checkout in self.CHECKOUTS.items():
            root = os.path.join(os.path.expanduser("~"), ".cache", "firemine", checkout)
            if not os.path.exists(os.path.join(root, "include", "llama.h")):
                continue
            with self.subTest(family):
                done = subprocess.run(["g++", "-fsyntax-only", "-Wall", "-std=c++17", "-Wno-deprecated-declarations", SOURCE, "-I" + os.path.join(root, "include"),
                                       "-I" + os.path.join(root, "ggml", "include")], capture_output=True, text=True, timeout=120)
                self.assertEqual((done.returncode, done.stderr), (0, ""), done.stderr)


class BuildScriptTest(unittest.TestCase):
    """The script's own checks, run in a copy of the layout (`<root>/scripts/build-ref-tool.sh`, `<root>/build-<family>/...`)."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="ref-tool-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        os.makedirs(os.path.join(self.root, "scripts"))
        shutil.copy(SCRIPT, os.path.join(self.root, "scripts", "build-ref-tool.sh"))
        os.makedirs(os.path.join(self.root, "overgear", "ref_tool"))
        self.source = self.touch("overgear/ref_tool/ref_tool.cpp", 100)
        self.cache = os.path.join(self.root, "cache")  # an empty XDG cache: no llama.cpp checkout in it

    def touch(self, relative: str, mtime: int) -> str:
        path = os.path.join(self.root, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("x")
        os.chmod(path, 0o755)
        os.utime(path, (mtime, mtime))
        return path

    def run_script(self, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, XDG_CACHE_HOME=self.cache)
        return subprocess.run(["bash", os.path.join(self.root, "scripts", "build-ref-tool.sh"), *args], capture_output=True, text=True,
                              env=env, timeout=60)

    def test_the_script_is_valid_bash(self):
        done = subprocess.run(["bash", "-n", SCRIPT], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_the_script_is_executable(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK))

    def test_the_script_names_its_output_directory_and_its_compile_line(self):
        text = read(SCRIPT)
        self.assertIn("build-ref-tool", text)
        for part in ("g++", "-O2", "-std=c++17", "llama.cpp-upstream", "llama.cpp-next", "llama.cpp-fm", "include", "ggml/include", "-lllama", "-lggml", "-lggml-base",
                     "-lggml-cpu", "-rpath", "--enable-new-dtags", "build-$FAMILY", "build-ref-tool/$FAMILY/$flavour/ref_tool"):
            self.assertIn(part, text, part)
        self.assertRegex(text, r"\$\{2:-all\}", "the flavour defaults to all")
        # a DT_RUNPATH, not a DT_RPATH: the loader looks at LD_LIBRARY_PATH before the first, after the second (`numerics.check_tool` refuses the other)
        self.assertRegex(text, r"-Wl,--enable-new-dtags[^\n]*-Wl,-rpath,")

    def test_the_family_is_asked_for_and_is_one_of_the_three(self):
        for args in ((), ("cuda",), ("vulkan",), ("llama-hip",), ("llama-next-vulkan",), ("strata",)):
            with self.subTest(args=args):
                done = self.run_script(*args)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("usage: scripts/build-ref-tool.sh <llama|llama-next|llama-fm> [vulkan|hip|all]", done.stderr)

    def test_an_unknown_flavour_is_exit_2(self):
        for family in ("llama", "llama-next", "llama-fm"):
            done = self.run_script(family, "cuda")
            self.assertEqual((done.returncode, "vulkan" in done.stderr), (2, True))

    def test_too_many_arguments_are_exit_2(self):
        self.assertEqual(self.run_script("llama", "vulkan", "hip").returncode, 2)
        self.assertEqual(self.run_script("llama", "vulkan", "all").returncode, 2)

    def test_a_missing_llama_build_is_refused_with_the_command_that_builds_it(self):
        self.touch("build-llama/vulkan/bin/libllama.so", 50)
        done = self.run_script("llama", "all")
        self.assertEqual(done.returncode, 1)
        self.assertIn("build-llama/hip", done.stderr)
        self.assertIn("scripts/build-llama.sh --backend hip", done.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.root, "build-ref-tool")), "nothing is built when one flavour is refused")

    def test_a_missing_llama_next_build_is_refused_with_the_command_of_its_own_script_and_the_other_family_is_not_looked_at(self):
        self.touch("build-llama/vulkan/bin/libllama.so", 50)  # the first family's build is no help to the second
        self.touch("build-llama/hip/bin/libllama.so", 50)
        for args in (("llama-next",), ("llama-next", "all"), ("llama-next", "vulkan")):
            with self.subTest(args=args):
                done = self.run_script(*args)
                self.assertEqual(done.returncode, 1)
                self.assertIn("build-llama-next/vulkan is missing: run scripts/build-llama-next.sh --backend vulkan", done.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.root, "build-ref-tool")))

    def test_a_flavour_asked_for_alone_does_not_need_the_other(self):
        for family in ("llama", "llama-next", "llama-fm"):
            with self.subTest(family=family):
                self.touch("build-%s/vulkan/bin/libllama.so" % family, 50)
                self.touch("build-ref-tool/%s/vulkan/ref_tool" % family, 200)
                done = self.run_script(family, "vulkan")
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn("build-ref-tool/%s/vulkan/ref_tool is up to date" % family, done.stdout)

    def test_a_tool_of_one_family_is_not_the_tool_of_the_other(self):
        self.touch("build-llama/vulkan/bin/libllama.so", 50)
        self.touch("build-llama-next/vulkan/bin/libllama.so", 50)
        self.touch("build-ref-tool/llama/vulkan/ref_tool", 200)
        done = self.run_script("llama-next", "vulkan")  # its tool is not there: the script goes to build it, and the checkout it would build against is missing
        self.assertEqual(done.returncode, 1)
        self.assertNotIn("up to date", done.stdout)
        self.assertIn("the llama.cpp headers are missing from %s" % os.path.join(self.cache, "firemine", "llama.cpp-next"), done.stderr)
        self.assertIn("run scripts/build-llama-next.sh", done.stderr)

    def test_a_tool_newer_than_its_source_and_the_library_is_left_alone(self):
        for family in ("llama", "llama-next", "llama-fm"):
            with self.subTest(family=family):
                self.touch("build-%s/vulkan/bin/libllama.so" % family, 50)
                self.touch("build-%s/hip/bin/libllama.so" % family, 50)
                tool = self.touch("build-ref-tool/%s/vulkan/ref_tool" % family, 200)
                self.touch("build-ref-tool/%s/hip/ref_tool" % family, 200)
                done = self.run_script(family)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(done.stdout.count("up to date"), 2)
                self.assertEqual(os.stat(tool).st_mtime, 200)

    def test_a_tool_older_than_the_library_is_rebuilt_and_a_missing_checkout_stops_it(self):
        for family in ("llama", "llama-next", "llama-fm"):
            with self.subTest(family=family):
                self.touch("build-%s/vulkan/bin/libllama.so" % family, 300)
                self.touch("build-ref-tool/%s/vulkan/ref_tool" % family, 200)
                done = self.run_script(family, "vulkan")
                self.assertEqual(done.returncode, 1)
                self.assertNotIn("up to date", done.stdout)
                self.assertIn("scripts/build-%s.sh" % family, done.stderr)

    def test_a_tool_older_than_its_source_is_rebuilt(self):
        for family in ("llama", "llama-next", "llama-fm"):
            with self.subTest(family=family):
                self.touch("build-%s/vulkan/bin/libllama.so" % family, 50)
                self.touch("build-ref-tool/%s/vulkan/ref_tool" % family, 90)
                done = self.run_script(family, "vulkan")
                self.assertEqual(done.returncode, 1)
                self.assertNotIn("up to date", done.stdout)


if __name__ == "__main__":
    unittest.main()
