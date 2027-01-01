import hashlib
import io
import os
import struct
import tempfile
import unittest

from firemine import gguf

from . import fixtures


class GgufReaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_metadata_and_skips_arrays(self):
        path = fixtures.qwen4exp_gguf(self.dir, layers=2)
        header = gguf.read_file(path)
        self.assertEqual(header.metadata["general.architecture"], "qwen4exp")
        self.assertEqual(header.metadata["qwen4exp.expert_count"], 512)
        tokens = header.metadata["tokenizer.ggml.tokens"]
        self.assertIsInstance(tokens, gguf.ArrayValue)
        self.assertEqual(tokens.count, 2000)

    def test_keeps_the_values_of_short_integer_arrays_only(self):
        ratios = ([0, 0, 0, 4] * 10 + [0])  # qwen4exp.attention.compress_ratios of Qwen4-35B-A3B: 41 entries
        long = list(range(gguf.MAX_KEPT_ARRAY + 1))
        path = fixtures.qwen4exp_gguf(self.dir, layers=2, metadata={
            "qwen4exp.attention.compress_ratios": ratios, "test.long_array": long})
        metadata = gguf.read_file(path).metadata
        kept = metadata["qwen4exp.attention.compress_ratios"]
        self.assertEqual((kept.count, kept.values), (41, tuple(ratios)))
        exactly = list(range(gguf.MAX_KEPT_ARRAY))  # the limit itself is kept; one more is skipped
        path = fixtures.qwen4exp_gguf(self.dir, name="limit.gguf", layers=2, metadata={"test.array": exactly})
        self.assertEqual(gguf.read_file(path).metadata["test.array"].values, tuple(exactly))
        self.assertEqual((metadata["test.long_array"].count, metadata["test.long_array"].values),
                         (gguf.MAX_KEPT_ARRAY + 1, None))
        self.assertIsNone(metadata["tokenizer.ggml.tokens"].values)  # strings are counted, not stored
        self.assertEqual(metadata["qwen4exp.expert_count"], 512)  # the values after an array are still read right

    def test_keeps_the_values_of_short_boolean_arrays_too(self):
        # muse-glimmer's sliding_window_pattern: one flag a layer, GGUF type BOOL (7), true for a layer that attends to a window only
        pattern = [True, True, True, False] * 13
        path = fixtures.swa_gguf(self.dir, **{"muse-glimmer.attention.sliding_window_pattern": pattern, "test.long_flags": [True] * (gguf.MAX_KEPT_ARRAY + 1)})
        metadata = gguf.read_file(path).metadata
        kept = metadata["muse-glimmer.attention.sliding_window_pattern"]
        self.assertEqual((kept.elem_type, kept.count, kept.values), (7, 52, tuple(pattern)))
        self.assertTrue(all(isinstance(flag, bool) for flag in kept.values))
        self.assertEqual((metadata["test.long_flags"].count, metadata["test.long_flags"].values), (gguf.MAX_KEPT_ARRAY + 1, None))  # a long one is counted, not stored
        self.assertEqual(metadata["muse-glimmer.attention.sliding_window"], 2048)  # the values after the arrays are still read right
        self.assertEqual(metadata["muse-glimmer.context_length"], 1048576)

    def test_tensor_directory_and_sizes(self):
        path = fixtures.qwen4exp_gguf(self.dir, layers=2)
        model = gguf.open_model(path)
        gate = model.tensors["blk.1.ffn_gate_exps.weight"]
        self.assertEqual(gate.dims, (2560, 640, 512))
        self.assertEqual(gate.type_name, "IQ3_S")
        self.assertEqual(gate.payload_bytes, 2560 * 640 * 512 // 256 * 110)
        self.assertEqual(gate.stored_bytes, gate.payload_bytes)  # 32-byte aligned already

    def test_truncated_file_is_reported(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "cut.gguf"), {"general.architecture": "llama"},
                                   [("a.weight", (4096, 4096), "Q8_0")], missing_bytes=1000)
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.read_file(path)
        self.assertEqual(caught.exception.code, "gguf_truncated")

    def test_a_header_from_a_stream_is_the_files_own(self):
        """What a download would bring is read from the first bytes of a file that is still elsewhere: with the size of the whole file they say what the file says, and any fewer of them say that they end early."""
        path = fixtures.qwen4exp_gguf(self.dir, layers=2, metadata={"test.long_array": list(range(gguf.MAX_KEPT_ARRAY + 1))})
        whole = gguf.read_file(path)
        with open(path, "rb") as stream:
            header = stream.read(whole.data_start)
        self.assertLess(len(header), whole.file_size)
        self.assertEqual(gguf.read_header(io.BytesIO(header), whole.file_size, path), whole)
        for cut in range(0, len(header) - whole.alignment, 499):  # also inside the arrays, whose bytes are passed over and not read
            with self.assertRaises(gguf.GgufError) as caught:
                gguf.read_header(io.BytesIO(header[:cut]), whole.file_size, path)
            self.assertEqual(caught.exception.code, "gguf_truncated", cut)

    def test_version_two_is_refused(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "old.gguf"), {"general.architecture": "llama"}, [], version=2)
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.read_file(path)
        self.assertEqual(caught.exception.code, "gguf_version")

    def test_not_gguf(self):
        path = os.path.join(self.dir, "x.gguf")
        with open(path, "wb") as stream:
            stream.write(b"PK\x03\x04" + b"\0" * 64)
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.read_file(path)
        self.assertEqual(caught.exception.code, "not_gguf")


    def test_architecture_alone_is_read_from_the_front_of_the_header(self):
        path = fixtures.qwen4exp_gguf(self.dir, layers=2)
        self.assertEqual(gguf.read_architecture(path), "qwen4exp")
        # the scan stops at the key: a header that is broken after it still answers, one broken before it does not
        with open(path, "rb") as stream:
            header = stream.read(2048)
        cut = os.path.join(self.dir, "cut.gguf")
        with open(cut, "wb") as stream:
            stream.write(header)  # tensors, tokenizer and the rest of the keys are missing
        self.assertEqual(gguf.read_architecture(cut), "qwen4exp")
        with open(cut, "wb") as stream:
            stream.write(header[:30])
        self.assertIsNone(gguf.read_architecture(cut))

    def test_architecture_is_none_for_what_is_not_a_model_header(self):
        nameless = fixtures.write_gguf(os.path.join(self.dir, "nameless.gguf"), {"general.name": "x"}, [])
        old = fixtures.write_gguf(os.path.join(self.dir, "old.gguf"), {"general.architecture": "llama"}, [], version=2)
        text = os.path.join(self.dir, "x.gguf")
        with open(text, "wb") as stream:
            stream.write(b"PK\x03\x04" + b"\0" * 64)
        empty = os.path.join(self.dir, "empty.gguf")
        open(empty, "wb").close()
        for path in (nameless, old, text, empty, os.path.join(self.dir, "missing.gguf")):
            self.assertIsNone(gguf.read_architecture(path), path)
        not_a_string = fixtures.write_gguf(os.path.join(self.dir, "number.gguf"), {"general.architecture": 7}, [])
        self.assertIsNone(gguf.read_architecture(not_a_string))


    def test_the_digest_of_a_metadata_value_is_the_sha256_of_its_stored_bytes(self):
        tokens = ["a", "bb", "\u00e8"]
        path = fixtures.write_gguf(os.path.join(self.dir, "t.gguf"), {"general.architecture": "llama", "tokenizer.ggml.tokens": tokens,
                                                                       "tokenizer.ggml.bos_token_id": 1}, [("token_embd.weight", (64, 100), "Q8_0")])
        stored = struct.pack("<IQ", 8, len(tokens)) + b"".join(struct.pack("<Q", len(t.encode())) + t.encode() for t in tokens)
        self.assertEqual(gguf.value_digest(path, "tokenizer.ggml.tokens"), hashlib.sha256(stored).hexdigest())
        self.assertEqual(gguf.value_digest(path, "tokenizer.ggml.bos_token_id"), hashlib.sha256(struct.pack("<I", 1)).hexdigest())

    def test_the_digest_tells_two_vocabularies_apart_and_does_not_depend_on_the_rest_of_the_file(self):
        def made(name, tokens, **extra):
            return fixtures.write_gguf(os.path.join(self.dir, name), {"general.architecture": "llama", "tokenizer.ggml.tokens": tokens, **extra},
                                       [("token_embd.weight", (64, 100), "Q8_0")])

        first, same, other, order = (made("a.gguf", ["a", "b"]), made("b.gguf", ["a", "b"], **{"general.name": "another name", "llama.block_count": 9}),
                                     made("c.gguf", ["a", "c"]), made("d.gguf", ["b", "a"]))
        digest = gguf.value_digest(first, "tokenizer.ggml.tokens")
        self.assertEqual(gguf.value_digest(same, "tokenizer.ggml.tokens"), digest)
        self.assertEqual(len({digest, gguf.value_digest(other, "tokenizer.ggml.tokens"), gguf.value_digest(order, "tokenizer.ggml.tokens")}), 3)

    def test_the_digest_is_none_for_a_key_the_header_does_not_have(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "n.gguf"), {"general.architecture": "llama"}, [])
        self.assertIsNone(gguf.value_digest(path, "tokenizer.ggml.tokens"))

    def test_a_file_that_is_not_a_gguf_v3_is_an_error_like_read_files(self):
        text = os.path.join(self.dir, "x.gguf")
        with open(text, "wb") as stream:
            stream.write(b"PK\x03\x04" + b"\0" * 64)
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.value_digest(text, "general.architecture")
        self.assertEqual(caught.exception.code, "not_gguf")
        old = fixtures.write_gguf(os.path.join(self.dir, "old.gguf"), {"general.architecture": "llama"}, [], version=2)
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.value_digest(old, "general.architecture")
        self.assertEqual(caught.exception.code, "gguf_version")
        with self.assertRaises(FileNotFoundError):
            gguf.value_digest(os.path.join(self.dir, "missing.gguf"), "general.architecture")

    def test_a_value_that_is_cut_short_is_an_error_not_a_digest_of_the_part(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "c.gguf"), {"general.architecture": "llama", "tokenizer.ggml.tokens": ["a", "b", "c"]}, [])
        with open(path, "rb") as stream:
            header = stream.read()
        cut = os.path.join(self.dir, "cut.gguf")
        with open(cut, "wb") as stream:
            stream.write(header[:len(header) - 20])
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.value_digest(cut, "tokenizer.ggml.tokens")
        self.assertEqual(caught.exception.code, "gguf_truncated")

class SplitShardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_any_shard_opens_the_whole_model(self):
        paths = fixtures.split_gguf(self.dir)
        model = gguf.open_model(paths[1])
        self.assertEqual(model.paths, paths)
        self.assertEqual(model.path, paths[0])
        self.assertEqual(model.metadata["general.architecture"], "qwen4exp")
        self.assertIn("blk.47.ffn_down_exps.weight", model.tensors)
        self.assertEqual(model.tensors["token_embd.weight"].shard, 1)

    def test_missing_shard_names_it(self):
        paths = fixtures.split_gguf(self.dir)
        os.remove(paths[2])
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.open_model(paths[0])
        self.assertEqual(caught.exception.code, "missing_shard")
        self.assertEqual(caught.exception.params["index"], 3)
        self.assertIn("is the download complete?", str(caught.exception))

    def test_shard_of_another_model_is_refused(self):
        paths = fixtures.split_gguf(self.dir)
        fixtures.write_gguf(paths[1], {"split.no": 1, "split.count": 2}, [])
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.open_model(paths[0])
        self.assertEqual(caught.exception.code, "split_mismatch")

    def test_unsplit_name_with_split_metadata_is_refused(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "renamed.gguf"),
                                   {"general.architecture": "qwen4exp", "split.no": 0, "split.count": 2}, [])
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.open_model(path)
        self.assertEqual(caught.exception.code, "split_mismatch")

    def test_a_first_shard_with_no_tensor_may_end_right_after_its_metadata(self):
        # unsloth's split GGUFs end shard 1 right after its metadata, with no padding to the data section's alignment
        # (DeepSeek-V4.1-Flash-1214 UD-IQ1_S, 5,782,365 bytes): llama.cpp loads it, and the launcher reads it too
        meta = {"general.architecture": "deepseek41", "split.no": 0, "split.count": 2, "split.tensors.count": 1,
                "test.pad": "x"}
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta))
        header += b"".join(fixtures._gguf_string(k) + fixtures._gguf_value(v) for k, v in meta.items())
        self.assertNotEqual(len(header) % 32, 0)  # the file ends before the aligned start of a data section
        first = os.path.join(self.dir, "m-00001-of-00002.gguf")
        with open(first, "wb") as stream:
            stream.write(header)
        fixtures.write_gguf(os.path.join(self.dir, "m-00002-of-00002.gguf"),
                            {"split.no": 1, "split.count": 2, "split.tensors.count": 1}, [("a.weight", (4096, 32), "Q8_0")])
        self.assertEqual(gguf.read_file(first).tensors, [])
        model = gguf.open_model(first)
        self.assertEqual(model.metadata["general.architecture"], "deepseek41")
        self.assertEqual(model.tensors["a.weight"].shard, 1)

    def test_a_file_with_tensors_that_ends_before_its_data_section_is_truncated(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "cut.gguf"), {"general.architecture": "llama", "test.pad": "x"},
                                   [("a.weight", (32, 1), "F32")])
        with open(path, "r+b") as stream:
            stream.truncate(os.path.getsize(path) - 128 - 1)  # the tensor's 128 bytes and one byte of the padding
        with self.assertRaises(gguf.GgufError) as caught:
            gguf.read_file(path)
        self.assertEqual(caught.exception.code, "gguf_truncated")

    def test_split_paths_keeps_spelling(self):
        self.assertEqual(gguf.split_paths("/m/model.gguf"), ["/m/model.gguf"])
        paths = fixtures.split_gguf(self.dir, stem="a-b", shards=2)
        self.assertEqual(gguf.split_paths(paths[1]), paths)


if __name__ == "__main__":
    unittest.main()
