import io
import json
import os
import tempfile
import unittest

from firemine import classify, gguf, media, modelname

from . import fixtures


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def assertRejected(self, path, code, **kwargs):
        with self.assertRaises(classify.Rejection) as caught:
            classify.classify(path, **kwargs)
        self.assertEqual(caught.exception.code, code, caught.exception.message)
        return caught.exception


class GgufClassifyTest(TempDirTest):
    def test_qwen4exp_descriptor(self):
        path = fixtures.qwen4exp_gguf(self.dir)
        d = classify.classify(path, data_dir=self.dir)
        self.assertEqual(d["arch"], "qwen4exp")
        self.assertTrue(d["moe"])
        self.assertEqual(d["params"]["layers"], 48)
        self.assertEqual(d["params"]["num_experts"], 512)
        self.assertEqual(d["params"]["num_experts_per_tok"], 10)
        self.assertEqual(d["quant"]["expert_gate_up"], ["IQ3_S"])
        self.assertEqual(d["quant"]["expert_down"], ["IQ4_NL"])
        self.assertEqual(len(d["experts_by_layer"]), 48)
        self.assertEqual(d["strata"]["tensor_problems"], [])
        self.assertGreater(d["bytes"]["experts"], 50e9)
        self.assertEqual(d["bytes"]["host_only"], 7680 * 248320)
        self.assertEqual(d["files"], [path])

    def test_split_model_classified_from_any_shard(self):
        paths = fixtures.split_gguf(self.dir)
        d = classify.classify(paths[2], data_dir=self.dir)
        self.assertEqual(d["path"], paths[0])
        self.assertEqual(d["files"], paths)
        self.assertEqual(d["strata"]["tensor_problems"], [])

    def test_headers_alone_give_the_descriptor_of_the_file(self):
        """A file that is still on the site is described before it is downloaded, from the first bytes of each of its parts and the size of each: as the file itself is, once it is here."""
        def model(path):
            shards = []
            for part in gguf.split_paths(path):
                with open(part, "rb") as stream:
                    header = stream.read(gguf.read_file(part).data_start)
                shards.append(gguf.read_header(io.BytesIO(header), os.path.getsize(part), part))
            return gguf.model_of(shards)

        for path, parts in ((fixtures.nemochonk_gguf(self.dir), 1), (fixtures.qwen4_gguf(self.dir), 2)):
            described = classify.describe(model(path))
            self.assertEqual(described, classify.classify(path))
            self.assertEqual((len(described["files"]), described["moe"], described["params"]["max_position_embeddings"]), (parts, True, 1048576))
        with self.assertRaises(classify.Rejection) as caught:  # what is no model is none before it is here either
            classify.describe(model(fixtures.dflash2_gguf(self.dir)))
        self.assertEqual(caught.exception.code, "auxiliary_gguf")

    def test_missing_shard(self):
        paths = fixtures.split_gguf(self.dir)
        os.remove(paths[1])
        error = self.assertRejected(paths[0], "missing_shard")
        self.assertIn("shard 2 of 3", error.message)

    def test_wrong_architecture_is_described_not_rejected(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "llama.gguf"),
                                   {"general.architecture": "llama", "llama.block_count": 32},
                                   [("token_embd.weight", (4096, 32000), "Q8_0")])
        d = classify.classify(path)
        self.assertEqual(d["arch"], "llama")
        self.assertFalse(d["moe"])
        self.assertNotIn("strata", d)

    def test_tokenizer_and_mtp_head(self):
        tokenizer = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
                     "tokenizer.ggml.tokens": ["t%d" % i for i in range(1000)]}
        path = fixtures.write_gguf(os.path.join(self.dir, "mtp.gguf"),
                                   {"general.architecture": "llama", "llama.block_count": 2,
                                    "llama.nextn_predict_layers": 1, **tokenizer},
                                   [("token_embd.weight", (64, 1000), "Q8_0"), ("output.weight", (64, 1000), "Q8_0")])
        d = classify.classify(path)
        self.assertEqual(d["vocab"], {"model": "gpt2", "pre": "qwen35", "size": 1000})
        self.assertEqual(d["mtp_head_row_bytes"], 2 * 34)  # 64 values of Q8_0: two blocks of 34 bytes
        # an MTP block with its own LM head multiplies by that one
        own = fixtures.write_gguf(os.path.join(self.dir, "own.gguf"),
                                  {"general.architecture": "llama", "llama.block_count": 2,
                                   "llama.nextn_predict_layers": 1, **tokenizer},
                                  [("output.weight", (64, 1000), "Q8_0"),
                                   ("blk.1.nextn.shared_head_head.weight", (128, 1000), "Q8_0")])
        self.assertEqual(classify.classify(own)["mtp_head_row_bytes"], 4 * 34)
        bare = fixtures.write_gguf(os.path.join(self.dir, "bare.gguf"),
                                   {"general.architecture": "llama", "llama.block_count": 2},
                                   [("token_embd.weight", (64, 1000), "Q8_0")])
        d = classify.classify(bare)
        self.assertEqual(d["vocab"], {"model": None, "pre": None, "size": None})
        self.assertIsNone(d["mtp_head_row_bytes"])

    def test_the_head_of_a_file_that_writes_four_dimensions_has_its_row_bytes_too(self):
        """Mistral 5 Nano's converter writes every matrix with four dimensions, (3072, 262144, 1, 1) for the output matrix: the rows of the head are the second one, and the trailing
        ones of 1 change nothing (the row bytes were None for the real file, so the matrix counted no VRAM for a draft vocabulary). A fourth dimension that is not 1 is not a matrix."""
        tokenizer = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "tekken-num3", "tokenizer.ggml.tokens": ["t%d" % i for i in range(1000)]}
        base = {"general.architecture": "llama", "llama.block_count": 2, "llama.nextn_predict_layers": 1, **tokenizer}
        four = fixtures.write_gguf(os.path.join(self.dir, "four.gguf"), base, [("output.weight", (64, 1000, 1, 1), "Q8_0")])
        self.assertEqual(classify.classify(four)["mtp_head_row_bytes"], 2 * 34)
        batch = fixtures.write_gguf(os.path.join(self.dir, "batch.gguf"), base, [("output.weight", (64, 1000, 2), "Q8_0")])
        self.assertIsNone(classify.classify(batch)["mtp_head_row_bytes"])

    def test_indexer_of_the_sparse_attention_layers(self):
        def facts(**metadata):
            params = classify.classify(fixtures.qwen4exp_gguf(self.dir, layers=4, metadata=metadata))["params"]
            return params["indexer_heads"], params["indexer_key_length"], params["indexer_block"]

        self.assertEqual(facts(), (None, None, None))  # no indexer keys
        indexer = {"qwen4exp.attention.indexer.head_count": 4, "qwen4exp.attention.indexer.key_length": 128}
        # 0 on the linear-attention layers, 4 on the full-attention ones: the block is the one non-zero entry
        self.assertEqual(facts(**indexer, **{"qwen4exp.attention.compress_ratios": [0, 0, 0, 4]}), (4, 128, 4))
        self.assertEqual(facts(**indexer), (4, 128, None))  # no ratios
        self.assertEqual(facts(**indexer, **{"qwen4exp.attention.compress_ratios": [0, 0, 0, 0]}), (4, 128, None))
        self.assertEqual(facts(**indexer, **{"qwen4exp.attention.compress_ratios": [0, 4, 0, 128]}), (4, 128, None))

    def test_kv_source_layers_and_compress_codes_of_deepseek41(self):
        d = classify.classify(fixtures.deepseek41_gguf(self.dir))
        params = d["params"]
        # the layers that own compressed K/V rows, and the code of every layer (43 entries for 40 layers: 0 on the first two, 2 on 18, 1 on 20)
        self.assertEqual(params["kv_source_layers"], [2, 8, 14, 20])
        self.assertEqual(params["compress_codes"], [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0])
        self.assertEqual((params["head_dim"], params["indexer_key_length"], params["num_key_value_heads"]), (512, 128, 1))
        self.assertIsNone(params["indexer_block"])  # two ratios, 2 and 1: no one pooling block
        self.assertEqual(json.loads(json.dumps(d))["params"]["kv_source_layers"], [2, 8, 14, 20])  # the registry stores it as JSON
        # absent: None. qwen4exp has the codes (its pooling ratio, 4) and no source layers
        bare = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="bare", **{
            "deepseek41.attention.kv_source_layers": None, "deepseek41.attention.compress_ratios": None}))["params"]
        self.assertEqual((bare["kv_source_layers"], bare["compress_codes"]), (None, None))
        qwen4 = classify.classify(fixtures.qwen4_gguf(self.dir))["params"]
        self.assertEqual((qwen4["kv_source_layers"], qwen4["compress_codes"]), (None, [0, 0, 0, 4] * 10 + [0]))

    def test_sliding_window_layers_from_the_pattern_array_or_the_period(self):
        # muse-glimmer: the per-layer array of the header (true: a window layer), three of four, 39 of 52
        params = classify.classify(fixtures.swa_gguf(self.dir))["params"]
        self.assertEqual(params["sliding_window"], 2048)
        self.assertEqual(params["swa_layers"], [1, 1, 1, 0] * 13)
        self.assertEqual((params["layers"], params["trunk_layers"], params["num_key_value_heads"], params["head_dim"], params["value_dim"]), (52, 52, 2, 128, 128))
        self.assertEqual(json.loads(json.dumps(classify.classify(fixtures.swa_gguf(self.dir))))["params"]["swa_layers"], [1, 1, 1, 0] * 13)  # the registry stores it as JSON
        # the period of llama.cpp's own form of the key (set_swa_pattern): layer il is a window layer when il % n < n - 1, so every n-th layer is full
        key = "muse-glimmer.attention.sliding_window_pattern"
        for period, expected in ((4, [1, 1, 1, 0] * 13), (3, [1, 1, 0] * 17 + [0]), (2, [1, 0] * 26), (1, [0] * 52), (0, [1] * 52)):
            swa = classify.classify(fixtures.swa_gguf(self.dir, name="period%d.gguf" % period, **{key: period}))["params"]["swa_layers"]
            self.assertEqual(swa, expected, period)
        # an array of integers (llama.cpp reads BOOL, UINT32 and INT32 arrays the same way) and a short one: the layers past its end are full
        ints = classify.classify(fixtures.swa_gguf(self.dir, name="ints.gguf", **{key: [1, 1, 0, 1]}))["params"]["swa_layers"]
        self.assertEqual(ints, [1, 1, 0, 1] + [0] * 48)
        self.assertEqual(len(classify.classify(fixtures.swa_gguf(self.dir, name="long.gguf", **{key: [True] * 60}))["params"]["swa_layers"]), 52)

    def test_a_period_that_does_not_divide_the_layers_counts_the_larger_of_llama_cpps_two_conventions(self):
        # `il % n < n - 1` is a window layer, but cohere2moe, laguna, smallthinker and modern-bert load the same key with dense_first (`il % n != 0`): the full layers come first in each
        # period. The two agree when the period divides the layers; when it does not, 50 layers of a period of 4 are 12 full layers by the first and 13 by the second, and the
        # matrix counts the 13: the one that costs more a token, the side on which a start holds
        key = "muse-glimmer.attention.sliding_window_pattern"
        flags = classify.classify(fixtures.swa_gguf(self.dir, **{key: 4, "muse-glimmer.block_count": 50}))["params"]["swa_layers"]
        self.assertEqual((len(flags), flags.count(0)), (50, 13))
        self.assertEqual(flags, [1, 1, 1, 0] * 12 + [0, 1])  # the first layer of the last, partial period is full too
        for period, layers, full in ((4, 52, 13), (4, 49, 13), (4, 51, 13), (4, 50, 13), (3, 52, 18), (2, 51, 26), (1, 50, 50), (7, 50, 8), (7, 49, 7)):
            swa = classify.classify(fixtures.swa_gguf(self.dir, name="p%d-%d.gguf" % (period, layers), **{key: period, "muse-glimmer.block_count": layers}))["params"]["swa_layers"]
            self.assertEqual(swa.count(0), full, (period, layers))
            self.assertEqual(-(-layers // period), full)
        # the multi-token block past the trunk is full whatever the period
        mtp = classify.classify(fixtures.swa_gguf(self.dir, name="mtp50.gguf", **{key: 4, "muse-glimmer.block_count": 51, "muse-glimmer.nextn_predict_layers": 1}))["params"]["swa_layers"]
        self.assertEqual((len(mtp), mtp.count(0), mtp[-1]), (51, 14, 0))

    def test_the_layers_of_the_multi_token_block_are_full_in_the_period_form(self):
        # set_swa_pattern makes the layers past n_layer() (the nextn block) full attention; the array form says what it says
        key = "muse-glimmer.attention.sliding_window_pattern"
        period = classify.classify(fixtures.swa_gguf(self.dir, **{key: 4, "muse-glimmer.block_count": 53, "muse-glimmer.nextn_predict_layers": 1}))["params"]
        self.assertEqual((period["trunk_layers"], len(period["swa_layers"]), period["swa_layers"][48:]), (52, 53, [1, 1, 1, 0, 0]))

    def test_no_pattern_in_the_header_is_none(self):
        # muse-glimmer's C++ has a period of 4 when the key is missing, and gpt-oss and gemma2 a period of 2: the header does not say, and the matrix does not guess
        key = "muse-glimmer.attention.sliding_window_pattern"
        bare = classify.classify(fixtures.swa_gguf(self.dir, **{key: None}))["params"]
        self.assertEqual((bare["sliding_window"], bare["swa_layers"]), (2048, None))
        none = classify.classify(fixtures.swa_gguf(self.dir, name="none.gguf", **{key: None, "muse-glimmer.attention.sliding_window": None}))["params"]
        self.assertEqual((none["sliding_window"], none["swa_layers"]), (None, None))
        long = classify.classify(fixtures.swa_gguf(self.dir, name="long.gguf", **{key: [True] * (gguf.MAX_KEPT_ARRAY + 1)}))["params"]
        self.assertIsNone(long["swa_layers"])  # an array too long to be kept
        for other in (fixtures.qwen4_gguf(self.dir), fixtures.dense_gguf(self.dir)):
            other = classify.classify(other)["params"]
            self.assertEqual((other["sliding_window"], other["swa_layers"]), (None, None))

    def test_the_layers_of_a_hybrid_model_come_from_the_header_arrays(self):
        # Mistral 5 Nano (nemochonk): the K/V heads of each block are an array, 0 on the 32 recurrent layers; 8 attention layers in the
        # trunk (blocks 3, 7, 12, 17, 22, 27, 32, 36) and the MTP block (40), which is one more
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        params = d["params"]
        self.assertEqual((d["arch"], d["moe"], d["mtp"]), ("nemochonk", True, True))
        self.assertEqual((params["layers"], params["nextn_predict_layers"], params["trunk_layers"]), (41, 1, 40))
        heads = params["kv_heads_by_layer"]
        self.assertEqual(len(heads), 41)
        self.assertEqual([block for block, count in enumerate(heads) if count], [3, 7, 12, 17, 22, 27, 32, 36, 40])
        self.assertEqual(sum(1 for count in heads[:40] if not count), 32)  # the recurrent layers of the trunk
        self.assertIsNone(params["num_key_value_heads"])  # not an integer in this header
        self.assertEqual((params["head_dim"], params["value_dim"], params["indexer_key_length"], params["indexer_heads"]), (256, 256, 128, 4))
        self.assertIsNone(params["indexer_block"])  # no compress_ratios: the indexer scores every cell, nothing is pooled
        self.assertEqual((params["ssm_conv_kernel"], params["ssm_group_count"], params["ssm_state_size"], params["ssm_inner_size"]),
                         (4, 24, 128, 1536))
        self.assertEqual(json.loads(json.dumps(d))["params"]["kv_heads_by_layer"], heads)  # the registry stores it as JSON
        # a header with one count for every layer, or none, has no array: qwen4exp, deepseek41 and the dense models keep their own rules
        for other in (fixtures.qwen4_gguf(self.dir), fixtures.dense_gguf(self.dir)):
            other = classify.classify(other)["params"]
            self.assertEqual((other["kv_heads_by_layer"], other["value_dim"], other["ssm_state_size"]), (None, None, None))

    def test_the_values_of_a_k_head_and_of_a_v_head_are_the_ones_that_llama_cpp_counts(self):
        """`head_sizes`: the header's `key_length` and `value_length`, and for the one that it does not name the embedding over the heads of the first layer, as llama.cpp's loader has them."""
        def sizes(**metadata):
            return classify.classify(fixtures.small_gguf(self.dir, **{"llama." + key: value for key, value in metadata.items()}))["params"]["head_sizes"]

        silent = {"embedding_length": 2560, "attention.head_count": 32}
        self.assertEqual(sizes(**silent), {"key": 80, "value": 80})
        self.assertEqual(sizes(**{**silent, "embedding_length": 2305}), {"key": 72, "value": 72})  # a whole division
        self.assertEqual(sizes(**silent, **{"attention.key_length": 64}), {"key": 64, "value": 80})  # a converter may write one of the two
        self.assertEqual(sizes(**silent, **{"attention.value_length": 128}), {"key": 80, "value": 128})
        self.assertEqual(sizes(**silent, **{"attention.key_length": 128, "attention.value_length": 128}), {"key": 128, "value": 128})
        # the heads of each layer, in an array: llama.cpp divides by the first layer's for every layer, and has no head at all when that layer has none
        self.assertEqual(sizes(**{**silent, "attention.head_count": [32, 16]}), {"key": 80, "value": 80})
        self.assertEqual(sizes(**{**silent, "attention.head_count": [0, 32]}), {})
        self.assertEqual(sizes(embedding_length=2560), {})
        # the sizes that only some headers name: the window layers' own, and the row of the indexer
        self.assertEqual(sizes(**silent, **{"attention.key_length_swa": 48, "attention.value_length_swa": 40}), {"key": 80, "value": 80, "key_swa": 48, "value_swa": 40})
        self.assertEqual(sizes(**silent, **{"attention.indexer.key_length": 128}), {"key": 80, "value": 80, "indexer_key": 128})
        self.assertEqual(classify.classify(fixtures.nemochonk_gguf(self.dir))["params"]["head_sizes"], {"key": 256, "value": 256, "indexer_key": 128})

    def test_the_experts_of_a_hybrid_model_are_counted_by_block_index(self):
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        by_block, size = d["bytes"]["experts_by_layer"], 2 * fixtures.tensor_bytes((256, 128, 512), "MXFP4")  # up and down, no gate
        self.assertEqual(len(by_block), 41)  # the list ends at the MTP block, the last with experts
        self.assertEqual([block for block, count in enumerate(by_block) if count], list(fixtures.NEMOCHONK_EXPERTS))
        self.assertEqual(set(by_block) - {0}, {size})
        for block in (0, 1, 2, 6, 38, 39):  # dense and attention-only blocks hold none: 0, and the index of the others stays theirs
            self.assertEqual(by_block[block], 0, block)
        self.assertEqual((sum(by_block), d["bytes"]["experts"]), (29 * size, 29 * size))
        # the MTP block (blk.40: attention, experts and the nextn projection) is the bytes llama.cpp loads for MTP drafts only
        model = gguf.open_model(d["path"])
        self.assertEqual(d["bytes"]["mtp"], sum(t.stored_bytes for name, t in model.tensors.items() if name.startswith("blk.40.")))
        self.assertGreater(d["bytes"]["mtp"], size)
        # the trunk alone: the file ends at blk.39, no head, no MTP bytes, and the array is the trunk's
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        self.assertEqual((trunk["mtp"], trunk["bytes"]["mtp"], trunk["params"]["trunk_layers"], len(trunk["params"]["kv_heads_by_layer"])),
                         (False, 0, 40, 40))
        self.assertEqual(len(trunk["bytes"]["experts_by_layer"]), 38)  # blk.37 is the last block with experts
        self.assertEqual(sum(trunk["bytes"]["experts_by_layer"]), 28 * size)

    def test_the_words_of_the_template_are_in_the_descriptor(self):
        """The launcher asks a model for an effort in the words of its own chat template (`efforts.words`): it reads them with the rest of the header."""
        for template, words in ((fixtures.chat_template("muse-glimmer"), ["low", "medium", "high", "xhigh"]), (fixtures.chat_template("nemochonk"), ["low", "high", "max"]),
                                (fixtures.chat_template("qwen35"), []), (7, [])):
            self.assertEqual(classify.classify(fixtures.small_gguf(self.dir, **{"tokenizer.chat_template": template}))["efforts"], words)
        self.assertEqual(classify.classify(fixtures.small_gguf(self.dir))["efforts"], [])  # a header with no template

    def test_a_new_field_of_the_descriptor_raises_its_version(self):
        self.assertEqual(classify.DESCRIPTOR_VERSION, 22)  # 15 added kv_heads_by_layer, value_dim and the ssm_* sizes of nemochonk, 16 quant.dense_formats and the up type of gate-less experts, 17 bytes.expert_largest_by_layer, 18 redefined `name`, 19 added `sliding_window` and `swa_layers`, 20 the family flux2_klein_4b, 21 added `efforts`, 22 added `head_sizes`

    def test_a_new_media_family_raises_the_version_too(self):
        """A model registered before its family was known has `media: None`, and the registry reads its file again only when the version is another."""
        self.assertEqual((classify.DESCRIPTOR_VERSION, sorted(media.FAMILIES)),
                         (22, ["flux2_klein_4b", "hyperflow_h3_flash", "ltx25", "minimax_h3", "minimax_h3_ref2va", "qwen_image21", "wan22_ti2v_5b"]))

    def test_the_name_of_a_model_is_the_headers_only_when_it_relates_to_the_file(self):
        """`Hf_Nano_Src` is what the publisher's tool wrote in the header of the Nano files: the registry, the Control Center and the campaign's intake showed it, and a search for
        a drafter of it found nothing. The name is the header's when every word of it is a word of the file's name, else the file's own name; the id is made from the file's name and
        path (`model_id`), never from the name, so it does not move."""
        nano = os.path.join(self.dir, "NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE.gguf")
        fixtures.nemochonk_gguf(self.dir, name=os.path.basename(nano), **{"general.name": "Hf_Nano_Src"})
        d = classify.classify(nano)
        self.assertEqual(d["name"], "NemoChonk-Nano-95B-A7B-Heretic")
        self.assertEqual(d["id"], classify.model_id("NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE", d["path"]))  # the id the registry has always made for this file
        self.assertTrue(d["id"].startswith("nemochonk-nano-95b-a7b-heretic-mxfp4-moe-"), d["id"])
        self.assertEqual(d["quant"]["label"], "NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE")  # what the packs and the label say stays the file's stem
        related = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="Qwen4-35B-A3B-UD-Q8_K_XL-heretic.gguf", metadata={"general.name": "Qwen4-35B-A3B"}))
        self.assertEqual(related["name"], "Qwen4-35B-A3B")
        unrelated = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="Qwen4-35B-A3B-UD-IQ3_S-heretic.gguf"))  # the fixture's header says `Qwen3.8 Flash Next test`
        self.assertEqual(unrelated["name"], "Qwen4-35B-A3B heretic")

    def test_a_file_that_has_no_name_of_its_own_in_the_header_is_called_by_its_file(self):
        path = fixtures.small_gguf(self.dir, "Gemma-4-E4B-Q8_0.gguf")  # no `general.name`
        d = classify.classify(path)
        self.assertEqual((d["name"], d["quant"]["label"]), ("Gemma-4-E4B", "Gemma-4-E4B-Q8_0"))

    def test_a_blob_without_an_extension_is_still_named_by_its_header(self):
        """Ollama's store keeps a model in a file named by a hash: nothing of the file's name is a name, and the id and the label are the header's."""
        path = fixtures.write_gguf(os.path.join(self.dir, "sha256-4f3c2a"), {"general.architecture": "llama", "llama.block_count": 2, "general.name": "Gemma 4 E4B"},
                                   [("token_embd.weight", (64, 1000), "Q8_0")])
        d = classify.classify(path)
        self.assertEqual((d["name"], d["quant"]["label"]), ("Gemma 4 E4B", "Gemma 4 E4B"))
        self.assertTrue(d["id"].startswith("gemma-4-e4b-"), d["id"])

    def test_the_rule_of_the_name_and_the_quantization_word_it_takes_out(self):
        nano = "/m/NemoChonk-Nano-95B-A7B-Heretic-GGUF/MXFP4_MOE/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
        for header, path, called in (
                ("Hf_Nano_Src", nano, "NemoChonk-Nano-95B-A7B-Heretic"),  # no word of it but `Nano` is the file's
                ("Qwen4-35B-A3B", "/m/Qwen4-35B-A3B-UD-Q8_K_XL-heretic-00001-of-00002.gguf", "Qwen4-35B-A3B"),
                ("Huihui Qwen3.5 4B Abliterated", "/m/Huihui-Qwen3.5-4B-abliterated.Q8_0.gguf", "Huihui Qwen3.5 4B Abliterated"),
                ("DeepSeek-V4.1-Flash-1214", "/m/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", "DeepSeek-V4.1-Flash-1214"),
                ("Qwen4 35B A3B test", "/m/Qwen4-35B-A3B-UD-Q3_K_XL-heretic-00001-of-00002.gguf", "Qwen4-35B-A3B heretic"),  # `test` is not a word of the file's
                (None, "/m/Gemma-4-E4B-Q8_0.gguf", "Gemma-4-E4B"), ("", "/m/Gemma-4-E4B-Q8_0.gguf", "Gemma-4-E4B"), ("  ", "/m/Gemma-4-E4B-Q8_0.gguf", "Gemma-4-E4B")):
            with self.subTest(header, path=os.path.basename(path)):
                self.assertEqual(modelname.model_name(header, path), called)
        self.assertEqual(modelname.model_name(None, "/m/Q8_0.gguf"), "Q8_0.gguf")  # nothing is left of a name that is only a quantization: the file's name as it is
        for name, word in (("Gemma-4-E4B-Q8_0.gguf", "Q8_0"), ("m-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL"), ("n-MXFP4_MOE-00001-of-00002.gguf", "MXFP4_MOE"), ("n-MXFP4.gguf", "MXFP4"), ("m.gguf", None)):
            with self.subTest(name):
                self.assertEqual(modelname.quant_word(name), word)

    def test_experts_with_no_gate_matrix_have_their_up_type_in_the_gate_up_place(self):
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        self.assertEqual(d["quant"]["expert_gate_up"], ["MXFP4"])
        self.assertEqual(d["quant"]["expert_down"], ["MXFP4"])
        self.assertEqual({tuple(pair) for block, pair in enumerate(d["experts_by_layer"]) if block in fixtures.NEMOCHONK_EXPERTS}, {("MXFP4", "MXFP4")})
        self.assertEqual({tuple(pair) for block, pair in enumerate(d["experts_by_layer"]) if block not in fixtures.NEMOCHONK_EXPERTS}, {(None, None)})
        # a model with gate, up and down matrices keeps its rule: both types when they differ, the one type when they do not
        self.assertEqual(classify.classify(fixtures.qwen4_gguf(self.dir))["experts_by_layer"][40], ["Q4_K", "Q4_K"])

    def test_the_dense_formats_are_the_formats_of_the_tensors_that_are_not_experts(self):
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        quant = d["quant"]
        self.assertEqual(quant["dense_formats"], {"BF16": quant["formats"]["BF16"], "F32": quant["formats"]["F32"]})
        self.assertEqual(sum(quant["dense_formats"].values()), d["bytes"]["weights"] - d["bytes"]["experts"])
        self.assertEqual(json.loads(json.dumps(d))["quant"]["dense_formats"], quant["dense_formats"])  # the registry stores it as JSON
        dense = classify.classify(fixtures.dense_gguf(self.dir))["quant"]  # no experts: every format is dense
        self.assertEqual(dense["dense_formats"], dense["formats"])

    def test_layers_of_the_model_proper_and_the_shard_of_the_ple_table(self):
        # Qwen4-35B-A3B: 41 blocks of which the last is the MTP layer, and the per-layer embedding table in shard 2
        d = classify.classify(fixtures.qwen4_gguf(self.dir))
        self.assertEqual((d["params"]["layers"], d["params"]["nextn_predict_layers"], d["params"]["trunk_layers"]), (41, 1, 40))
        self.assertEqual(d["ple_file"], d["files"][1])
        self.assertTrue(d["ple_file"].endswith("-00002-of-00002.gguf"))
        self.assertEqual(d["experts_by_layer"][40], ["Q4_K", "Q4_K"])  # the MTP block's are the last entry
        one = classify.classify(fixtures.qwen4_gguf(self.dir, stem="one", shards=1))
        self.assertEqual(one["ple_file"], one["path"])
        # a file without an MTP block has all its layers in the trunk; one without the table has no PLE file
        flash = classify.classify(fixtures.qwen4exp_gguf(self.dir, layers=3, metadata={"qwen4exp.block_count": 3}))
        self.assertEqual((flash["params"]["nextn_predict_layers"], flash["params"]["trunk_layers"]), (None, 3))
        self.assertTrue(flash["ple_file"].endswith("Flash-Next-IQ3.gguf"))
        bare = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="bare.gguf", layers=2,
                                                        drop={"per_layer_token_embd.weight"}))
        self.assertIsNone(bare["ple_file"])

    def test_the_mtp_block_has_its_own_bytes(self):
        # llama.cpp loads blk.40.* of Qwen4-35B-A3B for MTP drafts only: the matrix leaves it out of the weights of a DFlash2 launch
        path = fixtures.qwen4_gguf(self.dir)
        model = gguf.open_model(path)
        block = sum(t.stored_bytes for name, t in model.tensors.items() if name.startswith("blk.40."))
        d = classify.classify(path)
        self.assertGreater(block, 0)
        self.assertEqual(d["bytes"]["mtp"], block)
        self.assertLess(d["bytes"]["mtp"], d["bytes"]["weights"])
        # no MTP layer: nothing to leave out, whatever the last block holds
        flash = classify.classify(fixtures.qwen4exp_gguf(self.dir, layers=3, metadata={"qwen4exp.block_count": 3}))
        self.assertEqual(flash["bytes"]["mtp"], 0)
        self.assertEqual(classify.classify(fixtures.dense_gguf(self.dir))["bytes"]["mtp"], 0)

    def test_the_experts_of_each_block_have_their_own_bytes(self):
        # Unsloth's dynamic quants give layers different types, so the layers are of different sizes: llama.cpp's --n-cpu-moe N keeps
        # the experts of the first N blocks on the host and the matrix adds up the real ones
        def size(type_name):
            return 3 * fixtures.tensor_bytes((1024, 512, 64), type_name)

        d = classify.classify(fixtures.deepseek41_gguf(self.dir, expert_types={0: "Q4_K", 1: "IQ2_XXS", 39: "IQ2_XXS"}))
        by_layer = d["bytes"]["experts_by_layer"]
        self.assertEqual(len(by_layer), 40)
        self.assertEqual(by_layer[:3], [size("Q4_K"), size("IQ2_XXS"), size("IQ1_S")])
        self.assertEqual((by_layer[38], by_layer[39]), (size("IQ1_S"), size("IQ2_XXS")))
        self.assertEqual(len({size("Q4_K"), size("IQ2_XXS"), size("IQ1_S")}), 3)
        self.assertEqual(sum(by_layer), d["bytes"]["experts"])
        self.assertEqual(json.loads(json.dumps(d))["bytes"]["experts_by_layer"], by_layer)  # the registry stores it as JSON
        # the MTP block of Qwen4-35B-A3B is the last block and the last entry, with its own types
        qwen4 = classify.classify(fixtures.qwen4_gguf(self.dir))["bytes"]
        self.assertEqual(len(qwen4["experts_by_layer"]), 41)
        self.assertEqual(len(set(qwen4["experts_by_layer"][:40])), 1)
        self.assertNotEqual(qwen4["experts_by_layer"][40], qwen4["experts_by_layer"][0])
        self.assertEqual(sum(qwen4["experts_by_layer"]), qwen4["experts"])
        # a block without experts is 0, and the list ends at the last block that has some
        names = ["blk.%d.ffn_%s_exps.weight" % (layer, role) for layer in (1, 3) for role in ("gate", "up", "down")]
        sparse = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="sparse.gguf", layers=4, drop=names,
                                                          metadata={"qwen4exp.block_count": 4}))["bytes"]
        self.assertEqual(len(sparse["experts_by_layer"]), 3)
        self.assertEqual((sparse["experts_by_layer"][1], sparse["experts_by_layer"][0] > 0, sparse["experts_by_layer"][2] > 0),
                         (0, True, True))
        self.assertEqual(classify.classify(fixtures.dense_gguf(self.dir))["bytes"]["experts_by_layer"], [])

    def test_the_largest_expert_tensor_of_each_block_is_in_the_descriptor(self):
        # llama.cpp's expert cache keeps one bank for each expert tensor of a layer group, and a Vulkan buffer holds a limited size: the matrix reads the
        # largest of a block (nemochonk: up and down of one size, so half the block; qwen4exp: gate, up and down, which differ in type)
        for d in (classify.classify(fixtures.nemochonk_gguf(self.dir)), classify.classify(fixtures.qwen4_gguf(self.dir))):
            model = gguf.open_model(d["path"])
            largest, by_layer = d["bytes"]["expert_largest_by_layer"], d["bytes"]["experts_by_layer"]
            self.assertEqual(len(largest), len(by_layer))
            for block, total in enumerate(by_layer):
                tensors = [t.stored_bytes for name, t in model.tensors.items() if name.startswith("blk.%d.ffn_" % block) and "_exps." in name]
                self.assertEqual((largest[block], total), (max(tensors, default=0), sum(tensors)), (d["arch"], block))
            self.assertTrue(all(largest[block] * 3 >= total for block, total in enumerate(by_layer)))  # at most three tensors a block
        nemochonk = classify.classify(fixtures.nemochonk_gguf(self.dir))
        self.assertEqual({2 * big for big in nemochonk["bytes"]["expert_largest_by_layer"] if big}, {2 * fixtures.tensor_bytes((256, 128, 512), "MXFP4")})
        self.assertEqual(json.loads(json.dumps(nemochonk))["bytes"]["expert_largest_by_layer"], nemochonk["bytes"]["expert_largest_by_layer"])
        self.assertEqual(classify.classify(fixtures.dense_gguf(self.dir))["bytes"]["expert_largest_by_layer"], [])

    def test_embedding_matrix_bytes_and_tied_output(self):
        d = classify.classify(fixtures.qwen4exp_gguf(self.dir, layers=2))
        self.assertEqual(d["bytes"]["token_embd"], 2560 // 32 * 34 * 248320)  # Q8_0, 34 bytes a block of 32
        self.assertFalse(d["output_tied"])
        d = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="tied.gguf", layers=2, drop={"output.weight"}))
        self.assertTrue(d["output_tied"])
        d = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="bare.gguf", layers=2, drop={"token_embd.weight"}))
        self.assertEqual(d["bytes"]["token_embd"], 0)

    def test_missing_tensors_are_listed(self):
        path = fixtures.qwen4exp_gguf(self.dir, drop={"blk.7.ffn_down_exps.weight", "output.weight"})
        problems = classify.classify(path)["strata"]["tensor_problems"]
        self.assertIn("output.weight is missing", problems)
        self.assertIn("blk.7.ffn_down_exps.weight is missing", problems)

    def test_router_with_wrong_expert_count(self):
        path = fixtures.qwen4exp_gguf(self.dir, experts=256)  # tensors say 256, metadata says 512
        problems = classify.classify(path)["strata"]["tensor_problems"]
        self.assertTrue(any("ffn_gate_inp" in p for p in problems), problems)

    def test_mmproj_is_rejected(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "mmproj-F16.gguf"), {"general.architecture": "clip"}, [])
        self.assertRejected(path, "vision_projector")

    def test_control_vector_is_rejected(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "speed.gguf"),
                                   {"general.architecture": "controlvector"}, [("direction.1", (2560,), "F32")])
        self.assertRejected(path, "auxiliary_gguf")

    def test_dflash_drafter_is_rejected(self):
        # llama.cpp loads it with `-md` beside its target (firemine/dflash2.py); registered as a model it would be offered to llama.cpp,
        # which refuses to serve it
        path = fixtures.dflash2_gguf(self.dir, "RadixArk-Q8_0.gguf")
        error = self.assertRejected(path, "auxiliary_gguf")
        self.assertEqual(error.params["arch"], "dflash")
        self.assertIn("DFlash drafter", error.message)

    def test_missing_architecture(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "anon.gguf"), {"general.name": "x"}, [])
        self.assertRejected(path, "missing_architecture")

    def test_unknown_file(self):
        path = os.path.join(self.dir, "notes.txt")
        with open(path, "w") as stream:
            stream.write("hello world")
        self.assertRejected(path, "unknown_format")
        self.assertRejected(os.path.join(self.dir, "absent.gguf"), "path_not_found")

    def test_a_wrong_path_is_told_with_what_is_there(self):
        """The name in the document and the name of the file that was downloaded are easily two: the message shows what the folder has."""
        def said(*path):
            with self.assertRaises(classify.Rejection) as raised:
                classify.classify(os.path.join(self.dir, *path))
            return raised.exception.message
        absent = os.path.join(self.dir, "absent.gguf")
        self.assertEqual(said("absent.gguf"), "%s does not exist: there is no GGUF file in %s" % (absent, os.path.realpath(self.dir)))
        for number in range(7):
            open(os.path.join(self.dir, "m%d.gguf" % number), "w").close()
        open(os.path.join(self.dir, "notes.txt"), "w").close()
        self.assertEqual(said("absent.gguf"), "%s does not exist: the GGUF files in %s are m0.gguf, m1.gguf, m2.gguf, m3.gguf, m4.gguf and 2 more" % (absent, os.path.realpath(self.dir)))
        self.assertEqual(said("modles", "m0.gguf"), "%s does not exist: there is no folder %s" % (
            os.path.join(self.dir, "modles", "m0.gguf"), os.path.join(os.path.realpath(self.dir), "modles")))


class PackTest(TempDirTest):
    def test_pack_found_next_to_the_gguf(self):
        path = fixtures.qwen4exp_gguf(self.dir, name="Model-IQ3.gguf")
        fixtures.make_pack(os.path.join(self.dir, "Model-IQ3.pack"))
        facts = classify.classify(path, data_dir=self.dir)["strata"]
        self.assertEqual(facts["pack_dir"], os.path.join(self.dir, "Model-IQ3.pack"))
        self.assertIsNone(facts["pack_problem"])
        self.assertEqual(facts["pack_experts"], 512)

    def test_pack_in_data_dir_and_explicit(self):
        path = fixtures.qwen4exp_gguf(self.dir, name="M.gguf")
        data = os.path.join(self.dir, "data")
        fixtures.make_pack(os.path.join(data, "strata", "packs", "M"))
        self.assertIsNone(classify.classify(path, data_dir=data)["strata"]["pack_problem"])
        explicit = fixtures.make_pack(os.path.join(self.dir, "elsewhere"))
        self.assertEqual(classify.classify(path, pack_dir=explicit)["strata"]["pack_dir"], explicit)

    def test_bad_packs(self):
        newer = fixtures.make_pack(os.path.join(self.dir, "v5"), version=5)
        self.assertIn("v5", classify.check_pack(newer)[0])
        unfinished = fixtures.make_pack(os.path.join(self.dir, "unfinished"))
        os.remove(os.path.join(unfinished, "native_experts.txt"))
        self.assertIn("unfinished", classify.check_pack(unfinished)[0])
        self.assertIn("does not exist", classify.check_pack(os.path.join(self.dir, "none"))[0])

    def test_fingerprints(self):
        path = fixtures.qwen4exp_gguf(self.dir, layers=2)
        from firemine import gguf
        model = gguf.open_model(path)
        expert_bytes = {}
        for t in model.tensors.values():
            if "_exps." in t.name:
                expert_bytes[t.type_name] = expert_bytes.get(t.type_name, 0) + t.stored_bytes
        total = sum(t.stored_bytes for t in model.tensors.values())
        table = {"fam/exact": {"expert_bytes": expert_bytes, "bytes": total, "tensors": len(model.tensors)},
                 "fam/other": {"expert_bytes": {"Q2_0": 1}, "bytes": 1, "tensors": 1}}
        self.assertEqual(classify.fingerprint_verdict(model, table)["kind"], "known")
        table["fam/exact"]["bytes"] = 1
        self.assertEqual(classify.fingerprint_verdict(model, table)["kind"], "layout")
        self.assertEqual(classify.fingerprint_verdict(model, {})["kind"], "untested")

    def test_fingerprint_table_loads(self):
        table = classify.load_fingerprints()
        self.assertIn("unsloth/UD-IQ4_XS", table)
        self.assertFalse(any(k.startswith("_") for k in table))


class DirectoryTest(TempDirTest):
    def test_single_model_directory(self):
        path = fixtures.small_gguf(self.dir, "m.gguf")
        with open(os.path.join(self.dir, "README.md"), "w") as stream:
            stream.write("x")
        self.assertEqual(classify.classify(self.dir)["path"], path)

    def test_split_and_mmproj_count_once(self):
        paths = fixtures.split_gguf(self.dir)
        fixtures.write_gguf(os.path.join(self.dir, "mmproj-F16.gguf"), {"general.architecture": "clip"}, [])
        self.assertEqual(classify.classify(self.dir)["path"], paths[0])

    def test_ambiguous_directory(self):
        fixtures.small_gguf(self.dir, "a.gguf")
        fixtures.small_gguf(self.dir, "b.gguf")
        error = self.assertRejected(self.dir, "ambiguous_directory")
        self.assertEqual(len(error.params["candidates"]), 2)

    def test_the_files_that_go_beside_a_model_are_not_a_second_one(self):
        # the drafter of a model is looked for in the model's own folder (dflash2.find), where it made the folder ambiguous; the classifier itself refuses it as a model, and a
        # projector whose name does not begin with mmproj too
        path = fixtures.small_gguf(self.dir, "m.gguf")
        fixtures.dflash2_gguf(self.dir, "dflash-m-Q4_K.gguf")
        fixtures.write_gguf(os.path.join(self.dir, "m-mmproj-F16.gguf"), {"general.architecture": "clip"}, [])
        for name, code in (("dflash-m-Q4_K.gguf", "auxiliary_gguf"), ("m-mmproj-F16.gguf", "vision_projector")):
            self.assertRejected(os.path.join(self.dir, name), code)
        self.assertEqual(classify.classify(self.dir)["path"], path)
        # two models are a choice for the user still, between the two and not the files beside them
        fixtures.small_gguf(self.dir, "n.gguf")
        error = self.assertRejected(self.dir, "ambiguous_directory")
        self.assertEqual([os.path.basename(p) for p in error.params["candidates"]], ["m.gguf", "n.gguf"])
        self.assertNotIn("dflash", error.message)

    def test_a_split_model_and_its_drafter(self):
        paths = fixtures.split_gguf(self.dir)
        fixtures.dflash2_gguf(self.dir, "a-drafter-that-sorts-first.gguf")
        self.assertEqual(classify.classify(self.dir)["path"], paths[0])

    def test_a_file_that_does_not_say_what_it_is_stays_a_candidate(self):
        # stable-diffusion.cpp's files name no architecture, and a file that is cut short may be a model that is not whole: only a file that says it is an auxiliary one is left out
        fixtures.small_gguf(self.dir, "a.gguf")
        with open(os.path.join(self.dir, "b.gguf"), "wb") as stream:
            stream.write(b"GGUF")
        self.assertRejected(self.dir, "ambiguous_directory")

    def test_a_directory_of_auxiliary_files_alone(self):
        fixtures.dflash2_gguf(self.dir, "a.gguf")
        self.assertRejected(self.dir, "auxiliary_gguf")  # the one file is named, with what it is
        fixtures.dflash2_gguf(self.dir, "b.gguf")
        self.assertRejected(self.dir, "no_model_in_directory")

    def test_pack_and_checkpoint_directories(self):
        pack = fixtures.make_pack(os.path.join(self.dir, "pack"))
        self.assertRejected(pack, "strata_pack_directory")
        hf = os.path.join(self.dir, "hf")
        os.makedirs(hf)
        with open(os.path.join(hf, "config.json"), "w") as stream:
            json.dump({"architectures": ["Qwen3_5MoeForConditionalGeneration"]}, stream)
        open(os.path.join(hf, "model.safetensors"), "w").close()
        error = self.assertRejected(hf, "hf_checkpoint")
        self.assertIn("Qwen3_5MoeForConditionalGeneration", error.message)
        empty = os.path.join(self.dir, "empty")
        os.makedirs(empty)
        self.assertRejected(empty, "no_model_in_directory")


if __name__ == "__main__":
    unittest.main()
