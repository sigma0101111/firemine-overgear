import os
import tempfile
import time
import unittest

from firemine import classify, dflash2

from . import fixtures


class DrafterTest(unittest.TestCase):
    """The DFlash2 drafter files (firemine/dflash2.py): what a header says, and which target it fits."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.models = os.path.join(self.dir, "models")
        self.beside = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        os.makedirs(self.beside)
        self.target = classify.classify(fixtures.qwen4_gguf(self.beside))

    def tearDown(self):
        self.tmp.cleanup()

    def drafter(self, name="DFlash2-Q8_0.gguf", folder=None, **kwargs):
        os.makedirs(folder or self.beside, exist_ok=True)
        return fixtures.dflash2_gguf(folder or self.beside, name, **kwargs)

    def test_a_drafter_is_read_from_its_header(self):
        facts = dflash2.read(self.drafter())
        self.assertEqual(facts["path"], os.path.join(self.beside, "DFlash2-Q8_0.gguf"))
        self.assertEqual((facts["hidden_size"], facts["block_size"], facts["target_layers"]), (2048, 8, (20, 24, 28, 32, 36)))
        self.assertEqual(facts["vocab"], {"model": "gpt2", "pre": "qwen4", "size": 1000})
        # the bytes llama.cpp puts on the GPU: the tensors, not the tokenizer in the file's header
        self.assertEqual(facts["bytes"], 5 * 2048 * 2048 // 32 * 34 + 2048 * 4 + 2048 * 256 * 2 + 256 * 1000 * 2
                         + 5 * (2048 * 256 // 32 * 34 + 2048 * 6144 // 32 * 34))
        self.assertLess(facts["bytes"], os.path.getsize(facts["path"]))
        self.assertTrue(dflash2.fits(facts, self.target))

    def test_what_is_not_a_dflash2_drafter_is_not_read_as_one(self):
        self.assertIsNone(dflash2.read(self.target["path"]))  # a model
        self.assertIsNone(dflash2.read(self.drafter("plain.gguf", drop=("selector_hidden.weight",))))  # DFlash, neither DFlash2 nor DSpark
        self.assertIsNone(dflash2.read(self.drafter("nolayers.gguf", **{"dflash.target_layers": None})))
        self.assertIsNone(dflash2.read(os.path.join(self.beside, "missing.gguf")))
        notgguf = os.path.join(self.beside, "x.gguf")
        with open(notgguf, "wb") as stream:
            stream.write(b"not a gguf")
        self.assertIsNone(dflash2.read(notgguf))

    def test_a_dspark_drafter_is_told_from_a_dflash2_one_by_its_markov_head(self):
        for drop in ((), ("selector_hidden.weight",)):  # with a selector too, as some have, it is still DSpark (llama.cpp's own order)
            facts = dflash2.read(fixtures.dspark_gguf(self.beside, drop=drop))
            self.assertEqual((facts["kind"], facts["block_size"], facts["most_drafts"]), ("dspark", 5, 5))  # it samples from the anchor: the whole block
        self.assertEqual(facts["experts"], 3 * 2048 * 256 * 8 // 32 * 34)  # the three tensors of the one layer's 8 experts
        self.assertGreater(facts["bytes"], facts["experts"])
        self.assertTrue(dflash2.fits(facts, self.target))
        self.assertEqual(dflash2.read(fixtures.dspark_gguf(self.beside, **{"dflash.sample_from_anchor": None}))["most_drafts"], 4)
        plain = dflash2.read(self.drafter(**{"dflash.sample_from_anchor": True}))  # a DFlash2 one has the bonus token in its block whatever its header says
        self.assertEqual((plain["kind"], plain["experts"], plain["block_size"], plain["most_drafts"]), ("dflash2", 0, 8, 7))

    def test_a_kind_that_is_asked_for_is_the_only_one_looked_at(self):
        spark = fixtures.dspark_gguf(self.beside)
        self.assertEqual(dflash2.find(self.target)[0]["path"], spark)  # any kind
        self.assertEqual(dflash2.find(self.target, kind="dspark")[0]["path"], spark)
        drafter, problem = dflash2.find(self.target, kind="dflash2")
        self.assertIsNone(drafter)
        self.assertIn("no DFlash2 drafter fits", problem)
        self.assertNotIsInstance(problem, dflash2.Ambiguous)
        selector = self.drafter()
        self.assertEqual([dflash2.find(self.target, kind=kind)[0]["path"] for kind in dflash2.KINDS], [selector, spark])
        drafter, problem = dflash2.find(self.target)  # one of each: no choice is made between them either
        self.assertEqual((drafter, type(problem)), (None, dflash2.Ambiguous))
        self.assertIn("several drafters fit this model", problem)

    def test_a_drafter_fits_by_hidden_size_tokenizer_and_layers(self):
        def fits(**metadata):
            return dflash2.fits(dflash2.read(self.drafter("d.gguf", **metadata)), self.target)

        self.assertTrue(fits())
        self.assertFalse(fits(**{"dflash.embedding_length": 2560}))  # another hidden size
        self.assertFalse(fits(**{"tokenizer.ggml.pre": "qwen35"}))  # the Qwen3.5 tokenizer: same tokens, another family
        self.assertFalse(fits(**{"tokenizer.ggml.model": "llama"}))
        self.assertFalse(fits(**{"tokenizer.ggml.tokens": ["tok%d" % i for i in range(999)]}))  # another vocabulary size
        self.assertFalse(fits(**{"dflash.target_layers": [20, 24, 28, 32, 40]}))  # layer 40 is the MTP block, not the trunk
        self.assertTrue(fits(**{"dflash.target_layers": [20, 24, 28, 32, 39]}))
        self.assertFalse(fits(**{"dflash.block_size": 1}))  # no draft fits a block of one
        self.assertTrue(fits(**{"dflash.block_size": None}))  # llama.cpp assumes 16 without the key
        no_tokenizer = classify.classify(fixtures.qwen4_gguf(self.beside, stem="plain", **{"tokenizer.ggml.pre": None}))
        self.assertFalse(dflash2.fits(dflash2.read(self.drafter("d.gguf")), no_tokenizer))  # nothing to compare
        self.assertFalse(dflash2.fits(dflash2.read(self.drafter("d.gguf")), classify.classify(fixtures.dense_gguf(self.dir))))

    def test_found_beside_the_model_whatever_it_is_called(self):
        self.assertIn("no drafter fits", dflash2.find(self.target)[1])
        path = self.drafter("anything-at-all.gguf")
        drafter, problem = dflash2.find(self.target)
        self.assertEqual((drafter["path"], problem), (path, None))
        # a file called like a drafter that is another kind of model is not one; neither are the model's own files
        fixtures.write_gguf(os.path.join(self.beside, "dflash2.gguf"), {"general.architecture": "llama"}, [])
        self.assertEqual(dflash2.find(self.target)[0]["path"], path)

    def test_found_in_a_folder_of_the_models_directory_when_none_is_beside_the_model(self):
        path = self.drafter(folder=os.path.join(self.models, "Qwen4-35B-A3B-DFlash2-RadixArk"))
        self.assertIsNone(dflash2.find(self.target)[0])  # no models directory known: the model's folder only
        self.assertEqual(dflash2.find(self.target, self.models), (dflash2.read(path), None))
        top = self.drafter("top.gguf", folder=self.models)  # directly in the models directory too: a second one
        found, problem = dflash2.find(self.target, self.models)
        self.assertIsNone(found)
        self.assertIn("several DFlash2 drafters fit", problem)
        self.assertTrue(path in problem and top in problem)

    def test_the_model_s_own_folder_comes_first(self):
        far = self.drafter(folder=os.path.join(self.models, "elsewhere"))
        near = self.drafter("near.gguf")
        self.assertEqual(dflash2.find(self.target, self.models)[0]["path"], near)
        os.remove(near)
        self.assertEqual(dflash2.find(self.target, self.models)[0]["path"], far)

    def test_no_choice_is_made_between_drafters_that_fit(self):
        first, second = self.drafter("a.gguf"), self.drafter("b.gguf")
        os.utime(second, (time.time() + 100, time.time() + 100))  # neither the order of names nor the dates decide
        found, problem = dflash2.find(self.target)
        self.assertIsNone(found)
        self.assertIn("keep one of %s, %s" % (first, second), problem)
        os.remove(first)
        self.assertEqual(dflash2.find(self.target)[0]["path"], second)

    def test_several_that_fit_are_told_from_none_that_fits(self):
        # the launcher drafts a headless GGUF with the drafter that fits it by default: a lookup that finds several must not read as one that finds none
        # (the second would leave the start with no drafts and no word, the first is refused: matrix._llama_drafting)
        none = dflash2.find(self.target)[1]
        self.assertNotIsInstance(none, dflash2.Ambiguous)
        self.drafter("a.gguf")
        self.drafter("b.gguf")
        several = dflash2.find(self.target)[1]
        self.assertIsInstance(several, dflash2.Ambiguous)
        self.assertIn("several DFlash2 drafters fit", several)
        self.assertEqual(str(several), several)  # a sentence like any other

    def test_the_headers_of_a_models_tree_stay_cached_past_64_files(self):
        # llama.cpp's models directory holds more GGUF files than the cache once did (64): a lookup of each decision then read every header again,
        # in the order of the scan, which is the order that evicts the oldest first
        for number in range(80):
            with open(os.path.join(self.models, "file%02d.gguf" % number), "wb") as stream:
                stream.write(b"not a gguf")
        dflash2.find(self.target, self.models)
        before = dflash2._facts.cache_info().misses
        dflash2.find(self.target, self.models)
        self.assertEqual(dflash2._facts.cache_info().misses, before)

    def test_a_drafter_of_another_target_is_left_out(self):
        self.drafter("other-hidden.gguf", **{"dflash.embedding_length": 2560})
        self.drafter("other-tokenizer.gguf", **{"tokenizer.ggml.pre": "qwen35"})
        found, problem = dflash2.find(self.target, self.models)
        self.assertIsNone(found)
        self.assertIn("no drafter fits this model", problem)
        self.assertIn("hidden size 2048", problem)

    def test_a_file_that_changes_is_read_again(self):
        path = self.drafter()
        self.assertIsNotNone(dflash2.find(self.target)[0])
        self.drafter(**{"dflash.embedding_length": 2560})  # the same path, another drafter
        self.assertIsNone(dflash2.find(self.target)[0])
        self.drafter()
        os.utime(path, (time.time() + 5, time.time() + 5))
        self.assertIsNotNone(dflash2.find(self.target)[0])


class CheckpointTest(unittest.TestCase):
    """The DFlash2 checkpoints strata-q4 packs (firemine/dflash2.py): a folder of config.json and model.safetensors, read from what they
    declare, never from their names."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.models = os.path.join(self.dir, "models")
        self.beside = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        os.makedirs(self.beside)
        self.target = classify.classify(fixtures.qwen4_gguf(self.beside))

    def tearDown(self):
        self.tmp.cleanup()

    def checkpoint(self, name="Qwen4-DFlash2", folder=None, **kwargs):
        directory = os.path.join(folder or self.models, name)
        fixtures.dflash2_checkpoint(directory, **kwargs)
        return directory

    def test_a_checkpoint_is_read_from_its_config_and_its_header(self):
        directory = self.checkpoint("whatever-it-is-called")
        facts = dflash2.read_checkpoint(directory)
        self.assertEqual((facts["dir"], facts["safetensors"], facts["config"]),
                         (directory, os.path.join(directory, "model.safetensors"), os.path.join(directory, "config.json")))
        self.assertEqual((facts["hidden_size"], facts["vocab_size"], facts["block_size"], facts["target_layers"]),
                         (2048, 1000, 8, (19, 23, 27, 31, 35)))
        self.assertEqual(facts["bytes"], os.path.getsize(facts["safetensors"]))
        self.assertGreaterEqual(facts["mtime"], os.path.getmtime(facts["safetensors"]))
        self.assertTrue(dflash2.checkpoint_fits(facts, self.target))

    def test_what_is_not_a_dflash2_checkpoint_is_not_read_as_one(self):
        self.assertIsNone(dflash2.read_checkpoint(os.path.join(self.models, "missing")))
        self.assertIsNone(dflash2.read_checkpoint(self.beside))  # a folder of models
        self.assertIsNone(dflash2.read_checkpoint(self.checkpoint("llama", architectures=["LlamaForCausalLM"])))
        self.assertIsNone(dflash2.read_checkpoint(self.checkpoint("nolayers", dflash_config={"target_layer_ids": None})))
        self.assertIsNone(dflash2.read_checkpoint(self.checkpoint("strings", dflash_config={"target_layer_ids": ["19"]})))
        self.assertIsNone(dflash2.read_checkpoint(self.checkpoint("noconfig", dflash_config=None, architectures=None)))
        # DFlash, not DFlash2: no candidate selector in the tensors
        self.assertIsNone(dflash2.read_checkpoint(self.checkpoint("plain", drop=("candidate_selector.hidden_projection.weight",
                                                                                "candidate_selector.predecessor_codebook",
                                                                                "candidate_selector.successor_codebook"))))
        broken = self.checkpoint("broken")
        with open(os.path.join(broken, "model.safetensors"), "wb") as stream:
            stream.write(b"not safetensors")
        self.assertIsNone(dflash2.read_checkpoint(broken))
        bad_config = self.checkpoint("badjson")
        with open(os.path.join(bad_config, "config.json"), "w") as stream:
            stream.write("{")
        self.assertIsNone(dflash2.read_checkpoint(bad_config))

    def test_a_checkpoint_fits_by_hidden_size_tokens_and_layers(self):
        def fits(**kwargs):
            return dflash2.checkpoint_fits(dflash2.read_checkpoint(self.checkpoint("d", **kwargs)), self.target)

        self.assertTrue(fits())
        self.assertFalse(fits(hidden_size=2560))
        self.assertFalse(fits(vocab_size=999))  # another vocabulary
        self.assertFalse(fits(dflash_config={"target_layer_ids": [19, 23, 27, 31, 40]}))  # layer 40 is the MTP block, not the trunk
        self.assertTrue(fits(dflash_config={"target_layer_ids": [19, 23, 27, 31, 39]}))
        self.assertFalse(fits(dflash_config={"block_size": 1}))
        self.assertFalse(fits(dflash_config={"block_size": None}))  # no default is assumed: the pack tool needs it
        no_vocabulary = classify.classify(fixtures.qwen4_gguf(self.beside, stem="plain", **{"tokenizer.ggml.tokens": None}))
        self.assertFalse(dflash2.checkpoint_fits(dflash2.read_checkpoint(self.checkpoint("d")), no_vocabulary))  # nothing to compare

    def test_found_in_the_models_directory_and_the_model_s_own_folder_comes_first(self):
        self.assertIn("no DFlash2 checkpoint fits this model", dflash2.find_checkpoint(self.target, self.models)[1])
        far = self.checkpoint("far")
        self.assertIsNone(dflash2.find_checkpoint(self.target)[0])  # no models directory known: the model's folder only
        self.assertEqual(dflash2.find_checkpoint(self.target, self.models)[0]["dir"], far)
        fixtures.dflash2_checkpoint(self.beside)  # in the model's own folder (config.json and model.safetensors among its files)
        self.assertEqual(dflash2.find_checkpoint(self.target, self.models)[0]["dir"], self.beside)
        self.assertEqual(dflash2.find_checkpoint(self.target), (dflash2.read_checkpoint(self.beside), None))

    def test_no_choice_is_made_between_checkpoints_that_fit(self):
        first, second = self.checkpoint("a"), self.checkpoint("b")
        found, problem = dflash2.find_checkpoint(self.target, self.models)
        self.assertIsNone(found)
        self.assertIn("several DFlash2 drafters fit", problem)
        self.assertIn(os.path.join(first, "model.safetensors") + ", " + os.path.join(second, "model.safetensors"), problem)
        self.checkpoint("c", hidden_size=2560)  # another target's: not one of the candidates
        self.assertIn("several", dflash2.find_checkpoint(self.target, self.models)[1])

    def test_a_checkpoint_that_changes_is_read_again(self):
        directory = self.checkpoint("d")
        self.assertIsNotNone(dflash2.find_checkpoint(self.target, self.models)[0])
        self.checkpoint("d", hidden_size=2560)
        self.assertIsNone(dflash2.find_checkpoint(self.target, self.models)[0])
        later = time.time() + 5
        self.checkpoint("d")
        os.utime(os.path.join(directory, "config.json"), (later, later))
        self.assertAlmostEqual(dflash2.find_checkpoint(self.target, self.models)[0]["mtime"], later, places=3)  # the newer file's date

    def test_a_gguf_drafter_is_no_checkpoint_and_the_other_way_round(self):
        fixtures.dflash2_gguf(self.beside)
        self.assertIsNone(dflash2.find_checkpoint(self.target, self.models)[0])
        directory = self.checkpoint("d")
        self.assertEqual(dflash2.find(self.target, self.models)[0]["path"], os.path.join(self.beside, "DFlash2-Q8_0.gguf"))
        self.assertEqual(dflash2.find_checkpoint(self.target, self.models)[0]["dir"], directory)


if __name__ == "__main__":
    unittest.main()
