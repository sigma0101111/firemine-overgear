"""firemine/llama_arch.py: the architectures a llama.cpp checkout reads, and the three build scripts that write that list beside every build."""
import contextlib
import io
import os
import re
import subprocess
import tempfile
import unittest

from firemine import llama_arch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(REPO, "scripts")
# The checkout that the pin bump of 2026-12-18 made of b13448, and the launcher's pinned checkout (b12977 with firemine's patches).
NEXT_CHECKOUT = os.path.expanduser("~/.cache/firemine/overgear/lab/pinbump/llama-b13448-check")
OLD_CHECKOUT = os.path.expanduser("~/.cache/firemine/llama.cpp-upstream")

# The shape of src/llama-arch.cpp: the table of names, then maps keyed by other enumerations, comments of both kinds, and the entry
# that no architecture is.
EXCERPT = r'''
#include "llama-arch.h"

static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {
    { LLM_ARCH_CLIP,             "clip"             }, // dummy, only used by llama-quantize
    { LLM_ARCH_LLAMA,            "llama"            },
    { LLM_ARCH_QWEN35MOE,        "qwen35moe"        },
    // { LLM_ARCH_REMOVED,       "removed"          },
    /* { LLM_ARCH_BLOCKED,       "blocked"          },
       { LLM_ARCH_BLOCKED_TOO,   "blocked-too"      }, */
    { LLM_ARCH_NEMOCHONK,        "nemochonk"        },
    { LLM_ARCH_LLAMA,            "llama"            },
    { LLM_ARCH_UNKNOWN,          "(unknown)"        },
};

static const std::map<llm_kv, const char *> LLM_KV_NAMES = {
    { LLM_KV_GENERAL_TYPE,       "general.type"     },
    { LLM_KV_GENERAL_ARCHITECTURE, "general.architecture" },
};

static const std::map<llm_arch, std::map<llm_tensor, const char *>> LLM_TENSOR_NAMES = {
    {
        LLM_ARCH_LLAMA,
        {
            { LLM_TENSOR_TOKEN_EMBD,      "token_embd" },
        },
    },
};

llm_arch llm_arch_from_string(const std::string & name) {
    for (const auto & kv : LLM_ARCH_NAMES) { // "{ LLM_ARCH_IN_CODE, "in-code" }" is no entry
        if (kv.second == name) {
            return kv.first;
        }
    }
    return LLM_ARCH_UNKNOWN;
}
'''

# The shape of src/models/fm-archs.def, the table that overgear's patches add (scripts/llama-fm-patches): one line for each architecture that
# overgear writes, and comments that show the form of a line.
WRITTEN = '''
// The architectures whose graph is steered by the keys of the file (see fm-composed.h).
// FM_ARCH(enumerator, name in general.architecture, class of the model)
// FM_ARCH(FM_TAKEN_AWAY, "fm-taken-away", llama_model_fm_taken_away)
FM_ARCH(FM_COMPOSED, "fm-composed", llama_model_fm_composed)
  FM_ARCH( FM_ERGO , "fm-ergo-2" , llama_model_fm_ergo_2 )  // a part of its own
/* FM_ARCH(FM_BLOCKED, "fm-blocked", llama_model_fm_blocked) */
'''


class ArchitecturesTest(unittest.TestCase):
    def test_names_of_the_table_sorted_once_each(self):
        self.assertEqual(llama_arch.architectures(EXCERPT), ["clip", "llama", "nemochonk", "qwen35moe"])

    def test_comments_other_maps_and_the_unknown_entry_are_no_architectures(self):
        names = llama_arch.architectures(EXCERPT)
        for not_a_name in ("removed", "blocked", "blocked-too", "(unknown)", "general.type", "general.architecture", "token_embd", "in-code"):
            self.assertNotIn(not_a_name, names)

    def test_a_comment_marker_inside_a_name_does_not_hide_the_rest(self):
        text = '{ LLM_ARCH_A, "a//b" },\n{ LLM_ARCH_C, "c" },\n/* one */ { LLM_ARCH_D, "d" }, /* two */\n'
        self.assertEqual(llama_arch.architectures(text), ["a//b", "c", "d"])

    def test_a_file_without_an_entry_names_none(self):
        self.assertEqual(llama_arch.architectures("// { LLM_ARCH_X, \"x\" },\nint main() {}\n"), [])

    def test_the_names_that_overgear_gives_are_told_by_how_they_begin(self):
        for name in ("fm-composed", "fm-ergo-2"):
            self.assertIs(llama_arch.written(name), True, name)
        for name in ("llama", "fm", "fmha", "a-fm-b", "FM-COMPOSED", "", None):
            self.assertIs(llama_arch.written(name), False, name)


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.checkout = self.tmp.name

    def table(self, text, name="llama-arch.cpp"):
        path = os.path.join(self.checkout, "src", *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = llama_arch.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_prints_the_sorted_names_one_to_a_line(self):
        self.table(EXCERPT)
        self.assertEqual(self.run_main(self.checkout), (0, "clip\nllama\nnemochonk\nqwen35moe\n", ""))

    def test_a_checkout_without_the_file_is_an_error_that_names_the_path(self):
        code, out, err = self.run_main(self.checkout)
        self.assertEqual((code, out), (1, ""))
        self.assertIn(os.path.join(self.checkout, "src", "llama-arch.cpp"), err)

    def test_a_file_that_names_no_architecture_is_an_error(self):
        """A table that moved must stop the build script: an empty list would refuse every model."""
        self.table("int main() {}\n")
        code, out, err = self.run_main(self.checkout)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("lists no architecture", err)

    def test_the_family_of_the_written_engines_lists_only_its_own_names(self):
        """A tree with both tables is llama.cpp with overgear's patches. Its engine reads the ordinary architectures too, and the launcher keeps them on the builds that were measured
        with them: the list has the written names alone, whatever the other table says."""
        self.table(EXCERPT)
        self.table(WRITTEN, "models/fm-archs.def")
        self.assertEqual(self.run_main(self.checkout), (0, "fm-composed\nfm-ergo-2\n", ""))

    def test_a_file_without_such_lines_is_an_error(self):
        """Without a name the build script stops: the ordinary names in its place would offer the engine for every model."""
        self.table(EXCERPT)
        for text in ("", "// FM_ARCH(FM_COMPOSED, \"fm-composed\", llama_model_fm_composed)\n", "FM_ARCH(PLAIN, \"plain\", llama_model_plain)\n", "FM_ARCH(FM_X, fm-x, llama_model_fm_x)\n"):
            with self.subTest(text=text):
                self.table(text, "models/fm-archs.def")
                code, out, err = self.run_main(self.checkout)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(os.path.join(self.checkout, "src", "models", "fm-archs.def"), err)
                self.assertIn("lists no architecture", err)
                self.assertEqual(len(err.splitlines()), 1)

    # How the source gives an architecture its graph (src/llama-model.cpp), and two models: one drafts among a list, the other only says so in a comment.
    SWITCH = """
llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_QWEN35MOE:
            {
                return new llama_model_qwen35moe(params);
            }
        default: GGML_ABORT("none");
    }
}
"""
    READS = """
llama_model_qwen35moe::graph::graph(const llm_graph_params & params) { cur = build_lora_mm(model.output, cur); }
llama_model_qwen35moe::graph_mtp::graph_mtp(const llm_graph_params & params) {
    if (model.draft_head != nullptr) { cur = build_lora_mm(model.draft_head, cur); }
}
"""

    def test_the_architectures_whose_graph_drafts_among_a_list(self):
        self.table(EXCERPT)
        self.table(self.SWITCH, "llama-model.cpp")
        self.table("llama_model_llama::graph::graph(const llm_graph_params & params) { } // no draft_head here\n", "models/llama.cpp")
        self.assertEqual(self.run_main("--draft-vocabulary", self.checkout), (0, "", ""))  # none does: an answer
        self.table(self.READS, "models/qwen35moe.cpp")
        self.assertEqual(self.run_main("--draft-vocabulary", self.checkout), (0, "nemochonk\nqwen35moe\n", ""))
        self.table(self.READS.replace("qwen35moe", "moved"), "models/moved.cpp")  # a class that no case builds: the source moved
        code, out, err = self.run_main("--draft-vocabulary", self.checkout)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("builds llama_model_moved for no architecture", err)
        self.table("static void f() { use(model.draft_head); }\n", "models/moved.cpp")
        self.assertIn("before the first function of a llama_model_ class", self.run_main("--draft-vocabulary", self.checkout)[2])

    def test_one_checkout_is_needed(self):
        for argv in ((), ("one", "two")):
            with self.subTest(argv=argv):
                self.assertEqual(self.run_main(*argv)[0], 2)


class RealCheckoutsTest(unittest.TestCase):
    def names(self, checkout):
        if not os.path.isfile(os.path.join(checkout, llama_arch.ARCH_TABLE_FILE)):
            self.skipTest("%s is not on this machine" % checkout)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(llama_arch.main([checkout]), 0)
        return out.getvalue().splitlines()

    def test_b13448_reads_nemochonk(self):
        names = self.names(NEXT_CHECKOUT)
        self.assertIn("nemochonk", names)
        self.assertEqual(names, sorted(set(names)))
        self.assertNotIn("(unknown)", names)

    def test_the_pinned_checkout_does_not(self):
        names = self.names(OLD_CHECKOUT)
        self.assertNotIn("nemochonk", names)
        for read in ("llama", "deepseek41", "qwen35"):
            self.assertIn(read, names)


    def test_the_pinned_checkout_drafts_among_a_list_for_the_architectures_of_its_patches(self):
        if not os.path.isdir(os.path.join(OLD_CHECKOUT, llama_arch.MODELS_DIR)):
            self.skipTest("%s is not on this machine" % OLD_CHECKOUT)
        self.assertEqual(llama_arch.draft_vocabulary(OLD_CHECKOUT), ["qwen35", "qwen35moe", "qwen4exp"])


class BuildScriptsTest(unittest.TestCase):
    """The text of the scripts; tests/overgear/test_build_scripts.py runs them with fake tools."""

    def script(self, name):
        with open(os.path.join(SCRIPTS, name), encoding="utf-8") as handle:
            return handle.read()

    LLAMA = ("build-llama.sh", "build-llama-next.sh", "build-llama-fm.sh")

    def test_the_scripts_parse(self):
        for name in self.LLAMA:
            with self.subTest(script=name):
                done = subprocess.run(["bash", "-n", os.path.join(SCRIPTS, name)], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)

    def test_the_new_script_has_one_pin_and_keeps_its_own_paths(self):
        """The form of the line and not its commit: overgear's bump rewrites it, and no test may stand in the way of a bump."""
        text = self.script("build-llama-next.sh")
        self.assertEqual(len(re.findall(r"(?m)^PIN=[0-9a-f]{40}( +#.*)?$", text)), 1)
        self.assertRegex(text, r"(?m)^UPSTREAM=https://github\.com/ggml-org/llama\.cpp\.git$")
        self.assertIn('LLAMA="$CACHE/llama.cpp-next"', text)
        self.assertIn('echo "$REPO/build-llama-next/$1"', text)
        self.assertIn('PATCHES="$REPO/scripts/llama-next-patches"', text)
        self.assertIn("build-llama-next/$backend/bin/llama-server", text)
        # Nothing of the launcher's own engine: its checkout, its build directories, its patches.
        for old in ("llama.cpp-upstream", "build-llama/", "scripts/llama-patches"):
            self.assertNotIn(old, text)

    def test_the_new_script_says_why_it_exists_and_where_its_patches_are(self):
        header = "\n".join(self.script("build-llama-next.sh").splitlines()[:30])
        for fact in ("Mistral 5 Nano", "2026-12-18", "nemochonk", "scripts/llama-next-patches"):
            self.assertIn(fact, header)

    def test_the_patch_directory_has_a_readme_that_names_the_build_script(self):
        with open(os.path.join(SCRIPTS, "llama-next-patches", "README.md"), encoding="utf-8") as handle:
            self.assertIn("build-llama-next.sh", handle.read())

    def test_the_script_of_the_written_engines_is_frozen_at_its_release_and_keeps_its_own_paths(self):
        """The commit too, unlike the second script's: the patches of this family are made for this release, and nothing moves it (`overgear bump` refuses the family)."""
        text = self.script("build-llama-fm.sh")
        self.assertEqual(re.findall(r"(?m)^PIN=.*$", text), ["PIN=3ea58b123c87a5a9f414fd9cd7476092655e6b8f   # tag b13448, 2026-12-18"])
        self.assertRegex(text, r"(?m)^UPSTREAM=https://github\.com/ggml-org/llama\.cpp\.git$")
        for own in ('LLAMA="$CACHE/llama.cpp-fm"', 'echo "$REPO/build-llama-fm/$1"', 'PATCHES="$REPO/scripts/llama-fm-patches"', "build-llama-fm/$backend/bin/llama-server"):
            self.assertIn(own, text)
        for other in ("llama.cpp-upstream", "llama.cpp-next", "build-llama/", "build-llama-next/", "scripts/llama-patches", "scripts/llama-next-patches"):
            self.assertNotIn(other, text)
        with open(os.path.join(SCRIPTS, "llama-fm-patches", "README.md"), encoding="utf-8") as handle:
            self.assertIn("scripts/build-llama-fm.sh", handle.read())

    def test_every_llama_build_writes_the_list_beside_its_bin_directory(self):
        for name in self.LLAMA:
            with self.subTest(script=name):
                text = self.script(name)
                self.assertIn("-m firemine.llama_arch", text)
                self.assertRegex(text, r'architectures\.txt')
                self.assertEqual(text.count('write_architectures "$(build_dir "$backend")"'), 1, "one call, after each backend's build")

    def test_the_three_scripts_share_their_build_structure(self):
        """The second and the third script are the first one with their own checkout, build directory and patch directory: once those are put back, their lines
        of code are the same (the options, the configure lines, the targets, architectures.txt), but for llama-quantize, which only the third builds: overgear makes the
        smaller file of a written model with it.
        The `PIN=` lines are no part of the comparison: overgear's bump rewrites them, with their comments, as a routine step."""
        def code(name):
            lines = [line for line in self.script(name).splitlines() if line.strip() and not line.lstrip().startswith("#")]
            return [re.sub(r"^PIN=[0-9a-f]{40}.*$", "PIN=", line) for line in lines]

        first = code("build-llama.sh")
        self.assertEqual(first.count("PIN="), 1, "the first script has its PIN= line")
        for name, more in (("next", ""), ("fm", " llama-quantize")):
            with self.subTest(script=name):
                found = code("build-llama-%s.sh" % name)
                self.assertEqual(found.count("PIN="), 1, "it has its PIN= line")
                targets = "--target llama-server llama-tokenize"
                self.assertEqual(sum(targets + more + ' "${TEST_TARGETS[@]}"' in line for line in found), 1)
                restored = [line.replace("llama.cpp-" + name, "llama.cpp-upstream").replace("build-llama-%s/" % name, "build-llama/")
                            .replace("llama-%s-patches" % name, "llama-patches").replace(targets + more, targets) for line in found]
                self.assertEqual(restored, first, "a change to how llama.cpp is built is made in all three build scripts")


if __name__ == "__main__":
    unittest.main()
