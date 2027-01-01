"""The Control Center page names every engine the matrix has: the label and description of its card, its column in the speed table and
its build fact. These read the text of the pages; test_gui_pages.py runs their scripts."""
import os
import re
import unittest

from firemine import matrix, media

GUI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "firemine", "gui")
PICTURE_ENGINES = ("comfyui", "sdcpp")  # they make pictures and clips: no token speed, so no column of the speed table


def read(name: str) -> str:
    with open(os.path.join(GUI, name), encoding="utf-8") as stream:
        return stream.read()


def function(source: str, name: str) -> str:
    """The text of function `name` of the page's script: from its head to the brace that closes it at the same indentation."""
    found = re.search(r"^  (?:async )?function %s\(.*?^  \}$" % re.escape(name), source, re.M | re.S)
    if found is None:
        raise AssertionError("no function %s in the script" % name)
    return found.group(0)


class RequestsTest(unittest.TestCase):
    """What the page asks the launcher, and when."""

    def setUp(self):
        self.js = read("app.js")

    def test_the_models_are_read_again_when_a_reservation_of_the_gpu_begins_or_ends(self):
        """The verdicts on screen were made for the machine of the moment they were read: "Avvia" stayed off after a series ended, until the page was read again. The begin is
        when the launcher's engine has stopped for the reservation: the memory of one that is stopping is not back yet."""
        body = function(self.js, "renderGpuReservation")
        self.assertRegex(body, r"const taken = Boolean\(held\) && !ACTIVE_STATES\.includes\(engineStatus\(\)\.state\);")
        self.assertRegex(body, r"if \(state\.gpuTaken !== null && state\.gpuTaken !== taken\) loadModels\(\{ quiet: true \}\);")
        self.assertRegex(body, r"state\.gpuTaken = taken;")

    def test_the_folders_of_another_computer_are_asked_with_a_post(self):
        body = function(self.js, "loadSshFolders")
        self.assertRegex(body, r'api\("/api/opencode/ssh/folders", \{ method: "POST", body: \{')
        self.assertNotIn("ssh/folders?", self.js)


class EngineNamesTest(unittest.TestCase):
    def setUp(self):
        self.js, self.html = read("app.js"), read("index.html")

    def test_every_engine_has_a_label_and_a_description(self):
        for name in matrix.ENGINES:
            pattern = r'(?:ENGINE_INFO\["%s"\]\s*=|ENGINE_INFO\.%s\s*=|^\s+%s:)\s*\{\s*label: "[^"]+",\s*desc: "[^"]+",?\s*\}' % ((re.escape(name),) * 3)
            self.assertRegex(self.js, re.compile(pattern, re.M), name)

    def test_the_speed_table_has_a_column_for_every_language_engine_in_the_matrix_order(self):
        order = re.search(r"const ENGINE_ORDER = \[([^\]]*)\];", self.js)
        self.assertIsNotNone(order)
        self.assertEqual(re.findall(r'"([^"]+)"', order.group(1)), [name for name in matrix.ENGINES if name not in PICTURE_ENGINES])

    def test_the_engines_of_pictures_and_clips_are_those_of_the_families(self):
        # ready, they are no engine for the Benchmark (httpd.App.media_engine_running says the same of /v1)
        listed = re.search(r"const PICTURE_ENGINES = \[([^\]]*)\];", self.js)
        self.assertIsNotNone(listed)
        self.assertEqual(set(re.findall(r'"([^"]+)"', listed.group(1))), {spec["engine"] for spec in media.FAMILIES.values()})
        self.assertEqual(set(PICTURE_ENGINES), {spec["engine"] for spec in media.FAMILIES.values()})

    def test_the_glossary_names_every_strata_engine_and_the_model_it_reads(self):
        glossary = re.search(r"<summary>Motore</summary><p>(.*?)</p>", self.html, re.S).group(1)
        for name in (engine for engine in matrix.ENGINES if engine.startswith("strata")):
            label, model = re.search(r'(?:ENGINE_INFO\["%s"\] =|^\s+%s:) \{\s*label: "([^"]+)",\s*desc: "Legge (?:i|file) GGUF di (.+?)(?: con |:)' % ((re.escape(name),) * 2),
                                     self.js, re.M).groups()
            self.assertIn(label, glossary, name)
            self.assertIn(model, glossary, name)
        self.assertNotIn("l'unica che legge", glossary)  # the second llama.cpp is not the only one that reads its models

    def test_every_engine_has_its_build_fact_in_the_page_and_filled_by_the_script(self):
        listed = re.search(r"for \(const name of \[([^\]]*)\]\) setFact\(facts, `build-\$\{name\}`", self.js)
        self.assertIsNotNone(listed)
        filled = {"strata"} | set(re.findall(r'"([^"]+)"', listed.group(1)))  # strata's own line comes before the loop
        self.assertEqual(filled, set(matrix.ENGINES))
        for name in matrix.ENGINES:
            self.assertEqual(self.html.count('data-fact="build-%s"' % name), 1, name)

    def test_the_page_says_which_script_builds_each_llama_cpp(self):
        for script in ("scripts/build-llama.sh", "scripts/build-llama-next.sh", "scripts/build-llama-fm.sh"):
            self.assertIn("<code>%s</code>" % script, self.html)

    def test_the_page_no_longer_says_llama_cpp_reads_every_gguf_and_describes_the_other_pairs(self):
        self.assertNotIn("llama.cpp legge tutti", self.html)
        self.assertNotIn("Legge qualsiasi GGUF", self.js)
        for name in ("llama-next-vulkan", "llama-next-hip", "llama-fm-vulkan", "llama-fm-hip"):  # what the text says is the page's; that there is one is the test's
            description = re.search(r'ENGINE_INFO\["%s"\] = \{[^}]*desc: "([^"]*)"' % name, self.js)
            self.assertIsNotNone(description, name)
            self.assertTrue(description.group(1).strip(), name)

    def test_the_gates_warnings_and_options_of_the_nemochonk_row_have_their_italian_texts(self):
        # the codes and the keys of the row evaluate_strata_nemochonk makes (matrix.py): a gate or a warning without a text is titled by its code
        for code in ("nemochonk_geometry", "nemochonk_quant", "expert_slots", "ram_fit", "vram_fit"):
            self.assertRegex(self.js, r'\[\["(?:[a-z_]+", ")*%s"(?:, "[a-z_]+")*\],\s*"[^"]+"\]' % code, code)
        for code in ("drafts_off", "no_mtp_block", "chunk_not_measured", "engine_not_built", "engine_broken", "context_limited", "makes_room"):
            self.assertRegex(self.js, r'\[\["%s"\],\s*"[^"]+"\]' % code, code)
        block = re.search(r"const NEMOCHONK_CONFIG_TEXT = \{(.*?)\n  \};", self.js, re.S).group(1)
        for key in ("spec", "chunk", "vram_reserve_mib", "kv"):
            self.assertRegex(block, re.compile(r'^\s+%s: "[^"]+",$' % key, re.M), key)
        self.assertIn('engine === "strata-nemochonk"', self.js)  # renderConfig picks them for this engine alone

    def test_the_warning_that_a_build_lists_no_architectures_has_its_italian_text(self):
        self.assertRegex(self.js, r'\[\["architecture_unchecked"\],\s*"[^"]+"\]')

    def test_the_tunableop_warnings_have_their_italian_texts(self):
        for code in ("tunableop_table", "tunableop_tuning"):  # matrix.evaluate_media, ComfyuiAdapter.tunableop_problem
            self.assertRegex(self.js, r'\[\["%s"\],\s*"[^"]+"\]' % code, code)

    def test_the_warning_that_prompts_are_read_slower_past_a_length_has_its_italian_text(self):
        self.assertRegex(self.js, r'\[\["prompt_reading_slows"\],\s*"[^"]+"\]')

    def test_the_expert_cache_has_its_italian_texts(self):
        # the options a row of llama.cpp suggests for the expert cache (matrix.py `config`) and what its row says of it
        for key in ("moe_cache_mib", "moe_cache_cpu_share", "load_mode", "threads", "draft_ubatch"):
            self.assertRegex(self.js, re.compile(r'^\s+%s: "[^"]+",$' % key, re.M), key)
        for code in ("expert_cache", "expert_cache_tight", "expert_cache_early", "expert_cache_not_measured"):
            self.assertRegex(self.js, r'\[\["%s"\],\s*"[^"]+"\]' % code, code)

    def test_a_model_that_goes_to_the_pinned_build_has_a_title_of_its_own(self):
        # `architecture_deferred`: the build reads the architecture and the model runs on the pinned build for its patches. Under the title
        # of `architecture` ("the architecture is known by the engine") the page would say the opposite of what is true
        titles = {}
        for codes, title in re.findall(r'\[\[((?:"[a-z_]+"(?:,\s*)?)+)\],\s*"([^"]+)"\]', self.js):
            for code in re.findall(r'"([a-z_]+)"', codes):
                titles.setdefault(code, title)
        for code in matrix.ARCHITECTURE_GATES:
            self.assertIn(code, titles, code)
        self.assertNotEqual(titles["architecture_deferred"], titles["architecture"])
        self.assertIn("llama.cpp", titles["architecture_deferred"])


class MediaPageTest(unittest.TestCase):
    """The Immagini and Video pages against media.py: what a page offers for a family, the family accepts."""

    def setUp(self):
        self.js, self.html = read("media.js"), read("index.html")

    def test_every_preset_names_families_and_a_size_they_offer(self):
        block = re.search(r"const TEMPLATES = \{(.*?)\n  \};", self.js, re.S).group(1)
        presets = re.findall(r'\{ name: "([^"]+)", families: \[([^\]]+)\], size: \[(\d+), (\d+)\]', block)
        self.assertEqual(len(presets), block.count("{ name:"))
        named = set()
        for name, families, width, height in presets:
            for family in re.findall(r'"([^"]+)"', families):
                self.assertIn([int(width), int(height)], media.FAMILIES[family]["sizes"], (name, family))
                named.add(family)
        pictures = {family for family, spec in media.FAMILIES.items() if spec["kind"] == "image"}
        self.assertLessEqual(pictures, named)

    def test_the_forms_have_a_place_for_what_a_family_fixes_or_lacks(self):
        for tab in ("images", "video"):
            for element in ("steps-fixed", "negative-field"):  # a distilled model's steps; no negative prompt
                self.assertEqual(self.html.count('id="%s-%s"' % (tab, element)), 1, (tab, element))


if __name__ == "__main__":
    unittest.main()
