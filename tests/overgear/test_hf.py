import dataclasses
import hashlib
import http.client
import os
import re
import shutil
import tempfile
import unittest
import urllib.error
import urllib.parse
from collections import namedtuple
from unittest import mock

from firemine import gguf
from overgear import hf
from tests.launcher import fixtures

from .fake_hf import REPO, SHA, FakeHf

DISK = namedtuple("DiskUsage", "total used free")
MIB = 2**20


class HfTestCase(unittest.TestCase):
    def setUp(self):
        self.fake = FakeHf()
        self.addCleanup(self.fake.close)
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory, True)


class SearchAndListingTest(HfTestCase):
    def test_search_returns_the_api_order_and_the_fields(self):
        self.fake.api["/api/models"] = [
            {"id": "a/Qwen-GGUF", "modelId": "a/Qwen-GGUF", "downloads": 900, "likes": 12, "tags": ["gguf", "qwen"], "lastModified": "2026-12-01T10:00:00.000Z"},
            {"id": "b/Qwen-heretic-GGUF", "downloads": 5, "likes": 0, "tags": ["gguf", "heretic"]}]
        found = hf.search("qwen", limit=7, base_url=self.fake.url)
        self.assertEqual([item["id"] for item in found], ["a/Qwen-GGUF", "b/Qwen-heretic-GGUF"])
        self.assertEqual(found[0], {"id": "a/Qwen-GGUF", "downloads": 900, "likes": 12, "tags": ["gguf", "qwen"], "last_modified": "2026-12-01T10:00:00.000Z"})
        self.assertEqual(found[1]["last_modified"], None)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.fake.paths()[0]).query)
        self.assertEqual(query, {"search": ["qwen"], "filter": ["gguf"], "sort": ["downloads"], "direction": ["-1"], "limit": ["7"]})

    def test_search_without_the_gguf_filter_leaves_the_filter_out(self):
        self.fake.api["/api/models"] = [{"id": "a/Drafter", "downloads": 3, "likes": 0, "tags": ["safetensors"]}]
        self.assertEqual([item["id"] for item in hf.search("drafter", limit=5, gguf=False, base_url=self.fake.url)], ["a/Drafter"])
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.fake.paths()[0]).query)
        self.assertEqual(query, {"search": ["drafter"], "sort": ["downloads"], "direction": ["-1"], "limit": ["5"]})

    def test_revision_pins_the_commit_and_reads_the_card_metadata(self):
        self.fake.api["/api/models/" + REPO] = {"id": REPO, "sha": SHA, "tags": ["gguf"], "cardData": {"license": "apache-2.0"}, "lastModified": "2026-12-01T10:00:00.000Z", "siblings": []}
        self.assertEqual(hf.revision(REPO, base_url=self.fake.url), {"repo": REPO, "sha": SHA, "tags": ["gguf"], "card": {"license": "apache-2.0"}, "last_modified": "2026-12-01T10:00:00.000Z"})
        self.fake.api["/api/models/" + REPO] = {"id": REPO, "sha": SHA}
        self.assertEqual(hf.revision(REPO, base_url=self.fake.url), {"repo": REPO, "sha": SHA, "tags": [], "card": {}, "last_modified": None})
        self.fake.api["/api/models/before/Model-GGUF"] = lambda query: (307, {"Location": "/api/models/" + REPO}, {})
        self.assertEqual(hf.revision("before/Model-GGUF", base_url=self.fake.url)["repo"], REPO)  # a repository that was renamed: the site answers its old name with the new one

    def test_what_the_tags_say_it_was_made_from(self):
        for relation in ("quantized", "finetune", "adapter", "merge"):
            self.assertEqual(hf.made_from(["gguf", "base_model:Qwen/Qwen3-4B", "base_model:%s:Qwen/Qwen3-4B" % relation, "region:us"]), ("Qwen/Qwen3-4B", relation))
        two = ["base_model:merge:Qwen/Qwen3-4B", "base_model:merge:google/gemma-4-E4B-it"]
        for tags in ([], ["gguf", "abliterated"], two, ["base_model:Qwen/Qwen3-4B"], ["base_model:quantized:/workspace/out"], [None, 5]):  # none, a merge of two, a tag with no relation, what is no repository
            self.assertIsNone(hf.made_from(tags), tags)

    def tree(self, name="/api/models/%s/tree/%s" % (REPO, SHA)):
        first = [{"type": "directory", "path": "sub", "oid": "d"},
                 {"type": "file", "path": "m-Q8_0-00001-of-00002.gguf", "size": 100, "oid": "git1", "lfs": {"oid": "a" * 64, "size": 100, "pointerSize": 134}}]
        second = [{"type": "file", "path": "README.md", "size": 20, "oid": "git2"},
                  {"type": "file", "path": "sub/m-Q8_0-00002-of-00002.gguf", "size": 50, "oid": "git3", "lfs": {"oid": "b" * 64, "size": 50}}]

        def answer(query):
            if query.get("cursor") == ["2"]:
                return 200, {}, second
            return 200, {"Link": '<%s%s?recursive=true&cursor=2>; rel="next"' % (self.fake.url, name)}, first
        self.fake.api[name] = answer

    def test_files_follows_the_link_header(self):
        self.tree()
        listed = hf.files(REPO, SHA, base_url=self.fake.url)
        self.assertEqual(listed, [{"path": "m-Q8_0-00001-of-00002.gguf", "size": 100, "sha256": "a" * 64},
                                  {"path": "README.md", "size": 20, "sha256": None},
                                  {"path": "sub/m-Q8_0-00002-of-00002.gguf", "size": 50, "sha256": "b" * 64}])
        self.assertEqual(len(self.fake.requests), 2)
        self.assertIn("recursive=true", self.fake.paths()[0])

    def test_files_follows_a_relative_link_and_picks_the_next_among_several(self):
        name = "/api/models/%s/tree/%s" % (REPO, SHA)
        self.fake.api[name] = lambda query: ((200, {}, [{"type": "file", "path": "two", "size": 2}]) if query.get("cursor") else
                                             (200, {"Link": '<%s?cursor=1>; rel="prev", <%s?recursive=true&cursor=2>; rel="next"' % (name, name)},
                                              [{"type": "file", "path": "one", "size": 1}]))
        self.assertEqual([item["path"] for item in hf.files(REPO, SHA, base_url=self.fake.url)], ["one", "two"])

    def test_files_refuses_a_next_page_on_another_host(self):
        name = "/api/models/%s/tree/%s" % (REPO, SHA)
        self.fake.api[name] = lambda query: (200, {"Link": '<http://example.invalid/api/models/x?cursor=2>; rel="next"'}, [])
        with self.assertRaisesRegex(hf.HfError, "outside"):
            hf.files(REPO, SHA, base_url=self.fake.url)
        self.assertEqual(len(self.fake.requests), 1)

    def test_an_http_error_names_the_url_and_the_status(self):
        with self.assertRaises(hf.HfError) as caught:
            hf.revision("nobody/missing", base_url=self.fake.url)
        self.assertEqual(caught.exception.status, 404)
        self.assertIn("/api/models/nobody/missing", str(caught.exception))
        self.assertIn("404", str(caught.exception))
        with self.assertRaises(hf.HfError) as unreachable:
            hf.search("x", base_url="http://127.0.0.1:1")
        self.assertIsNone(unreachable.exception.status)

    def test_card_text_is_the_readme_at_the_commit_and_empty_without_one(self):
        self.fake.cards["/%s/raw/%s/README.md" % (REPO, SHA)] = "# Model\nabliterated with heretic\n"
        self.assertEqual(hf.card_text(REPO, SHA, base_url=self.fake.url), "# Model\nabliterated with heretic\n")
        self.assertEqual(hf.card_text("other/none", SHA, base_url=self.fake.url), "")

    def test_the_text_of_the_cards_is_searched(self):
        """An entry is the first that the site gave for these words on 2026-12-22, without the text of the card (`formatted`), most of its tags and its owner's picture (`authorData`)."""
        entry = {"repoId": "6b25189e1cf7f5daac4a5a81", "repoOwnerId": "656593929c09eb1447337e84", "name": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "isPrivate": False, "repoOwner": "unsloth",
                 "repoName": "NemoChonk-Nano-95B-A7B-Preview-GGUF", "type": "model", "likes": 153, "isReadmeFile": True, "readmeStartLine": 60, "fileName": "README.md", "updatedAt": 1797679204649,
                 "tags": "gguf, unsloth, mistral, base_model:mistralai/NemoChonk-Nano-95B-A7B-Preview, base_model:quantized:mistralai/NemoChonk-Nano-95B-A7B-Preview, license:other"}
        second = {**entry, "name": "jesdga/Mistral-5-Nano-Basalt", "repoOwner": "jesdga", "repoName": "Mistral-5-Nano-Basalt"}
        self.fake.api["/api/search/full-text"] = {"estimatedTotalHits": 69798, "hits": [entry, second, {**entry, "fileName": "config.json", "isReadmeFile": False}]}
        self.assertEqual(hf.cards("Mistral 5 Nano", base_url=self.fake.url), ["unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "jesdga/Mistral-5-Nano-Basalt"])  # each once, in the order of the site
        self.assertEqual(self.fake.paths(), ["/api/search/full-text?q=Mistral+5+Nano&type=model"])
        self.fake.api["/api/search/full-text"] = {"estimatedTotalHits": 0, "hits": []}
        self.assertEqual(hf.cards("Mistral 5 Nano", base_url=self.fake.url), [])
        for status, answer in ((401, {"error": "log in"}), (503, {}), (200, {}), (200, []), (200, "text"), (200, {"hits": None}), (200, {"hits": ["x"]}), (200, {"hits": [{"id": "a/b"}]})):
            self.fake.api["/api/search/full-text"] = lambda query, status=status, answer=answer: (status, {}, answer)
            with self.assertRaisesRegex(hf.HfError, "full-text|Mistral 5 Nano") as caught:
                hf.cards("Mistral 5 Nano", base_url=self.fake.url)
            self.assertEqual(caught.exception.status, status, answer)


class HeaderTest(HfTestCase):
    """The header of a GGUF file that stays on the site."""

    NAME = "m-Q8_0.gguf"

    def setUp(self):
        super().setUp()
        self.local = os.path.join(self.directory, self.NAME)
        fixtures.write_gguf(self.local, {"general.architecture": "llama", "tokenizer.chat_template": "x" * 3 * MIB}, [("token_embd.weight", (1024, 4096), "Q8_0")])
        with open(self.local, "rb") as stream:
            self.publish(stream.read())

    def publish(self, content: bytes):
        self.fake.blobs["%s/resolve/%s/%s" % (REPO, SHA, self.NAME)] = content
        self.size = len(content)

    def header(self):
        self.fake.requests.clear()
        return hf.header(REPO, SHA, self.NAME, self.size, base_url=self.fake.url)

    def ranges(self) -> list:
        return [headers.get("range") for path, headers in self.fake.requests if path.startswith("/cdn/")]

    def test_a_header_is_read_without_the_file(self):
        taken, read = [], http.client.HTTPResponse.read

        def counted(response, amount=None):
            content = read(response, amount)
            taken.append(len(content))
            return content

        self.assertGreater(self.size, 7 * MIB)
        for honoured in (True, False):  # a server that ignores Range sends the whole file each time
            self.fake.honour_range = honoured
            taken.clear()
            with mock.patch.object(http.client.HTTPResponse, "read", counted):
                self.assertEqual(self.header(), dataclasses.replace(gguf.read_file(self.local), path="%s/%s" % (REPO, self.NAME)))
            self.assertEqual(self.ranges(), ["bytes=0-1048575", "bytes=0-2097151", "bytes=0-4194303"])
            self.assertEqual([count for count in taken if count], [MIB, 2 * MIB, 4 * MIB])

    def test_a_header_that_cannot_be_read_is_not_asked_for_again(self):
        with mock.patch.object(hf, "HEADER_MAX_BYTES", 2 * MIB), self.assertRaises(gguf.GgufError) as caught:
            self.header()
        self.assertEqual((caught.exception.code, len(self.ranges())), ("gguf_truncated", 2))  # so long a header is no header
        self.fake.cuts = [1000]
        with self.assertRaisesRegex(hf.HfError, r"m-Q8_0\.gguf: 1000 of 1048576 bytes arrived"):
            self.header()  # a transfer that breaks off says nothing of the file
        self.publish(b"PK\3\4" + b"\0" * 3 * MIB)
        with self.assertRaises(gguf.GgufError) as caught:
            self.header()
        self.assertEqual((caught.exception.code, len(self.ranges())), ("not_gguf", 1))
        with open(self.local, "rb") as stream:
            self.publish(stream.read(5000))
        with self.assertRaises(gguf.GgufError) as caught:
            self.header()
        self.assertEqual((caught.exception.code, len(self.ranges())), ("gguf_truncated", 1))  # the site holds no more of it


class DownloadTest(HfTestCase):
    NAME = "m-Q8_0.gguf"

    def setUp(self):
        super().setUp()
        self.data = bytes((index * 7 + index // 256) % 256 for index in range(1000))
        self.sha256 = hashlib.sha256(self.data).hexdigest()
        self.fake.blobs["%s/resolve/%s/%s" % (REPO, SHA, self.NAME)] = self.data
        self.dest = os.path.join(self.directory, "models", "Model-GGUF", self.NAME)
        self.notes = []
        patch = mock.patch.object(hf, "_sleep")  # the pauses between the tries are recorded, never waited
        self.sleeps = patch.start()
        self.addCleanup(patch.stop)

    def download(self, **changes):
        arguments = dict(repo=REPO, sha=SHA, path=self.NAME, size=len(self.data), sha256=self.sha256, dest=self.dest, base_url=self.fake.url, note=self.notes.append)
        arguments.update(changes)
        return hf.download(**arguments)

    def make_part(self, content: bytes):
        os.makedirs(os.path.dirname(self.dest), exist_ok=True)
        with open(self.dest + ".part", "wb") as handle:
            handle.write(content)

    def final_range_headers(self):
        return [headers.get("range") for path, headers in self.fake.requests if path.startswith("/cdn/")]

    def read(self, path):
        with open(path, "rb") as handle:
            return handle.read()

    def test_a_whole_download_goes_through_the_pinned_resolve_and_a_redirect(self):
        self.assertEqual(self.download(), self.dest)
        self.assertEqual(self.read(self.dest), self.data)
        self.assertFalse(os.path.exists(self.dest + ".part"))
        self.assertEqual(self.fake.paths(), ["/%s/resolve/%s/%s" % (REPO, SHA, self.NAME), "/cdn/%s/resolve/%s/%s" % (REPO, SHA, self.NAME)])
        self.assertEqual(self.final_range_headers(), [None])

    def test_download_resumes_a_part_file_with_a_range_request(self):
        self.make_part(self.data[:100])
        self.download()
        self.assertEqual(self.final_range_headers(), ["bytes=100-"])
        self.assertEqual(self.read(self.dest), self.data)
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_download_starts_over_when_the_server_ignores_range(self):
        self.fake.honour_range = False
        self.make_part(self.data[:100])
        self.download()
        self.assertEqual(self.read(self.dest), self.data)
        self.assertEqual(self.final_range_headers(), ["bytes=100-"])
        self.assertTrue(any("ignores Range" in note for note in self.notes))

    def test_download_starts_over_when_the_part_is_too_large(self):
        self.make_part(self.data + b"x" * 200)
        self.download()
        self.assertEqual(self.read(self.dest), self.data)
        self.assertEqual(self.final_range_headers(), [None])

    def test_a_part_that_is_already_whole_is_checked_and_renamed_without_a_request(self):
        self.make_part(self.data)
        self.download()
        self.assertEqual(self.read(self.dest), self.data)
        self.assertEqual(self.fake.requests, [])

    def test_a_wrong_sha256_removes_the_part_and_raises(self):
        with self.assertRaisesRegex(hf.HfError, "sha256"):
            self.download(sha256="f" * 64)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_a_resumed_part_with_wrong_bytes_is_caught_by_the_whole_file_hash(self):
        self.make_part(b"\0" * 100)
        with self.assertRaisesRegex(hf.HfError, "sha256"):
            self.download()
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))
        self.download()
        self.assertEqual(self.read(self.dest), self.data)

    def test_a_file_that_does_not_list_a_sha256_is_checked_by_its_size(self):
        self.download(sha256=None)
        self.assertEqual(self.read(self.dest), self.data)
        os.unlink(self.dest)
        with self.assertRaisesRegex(hf.HfError, "bytes"):
            self.download(sha256=None, size=len(self.data) - 1)
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def url(self):
        return "%s/%s/resolve/%s/%s" % (self.fake.url, REPO, SHA, self.NAME)

    def retry_notes(self):
        return [note for note in self.notes if "broke off" in note]

    def test_a_stream_that_ends_short_is_resumed_by_itself_until_the_file_is_whole(self):
        self.fake.cuts = [300, 300]
        self.assertEqual(self.download(), self.dest)
        self.assertEqual(self.read(self.dest), self.data)
        self.assertFalse(os.path.exists(self.dest + ".part"))
        self.assertEqual(self.final_range_headers(), [None, "bytes=300-", "bytes=600-"])
        self.assertEqual(self.retry_notes(), [
            "%s: broke off at 300 of 1000 bytes (the stream ended early); resuming in 2 s, try 2 of 8" % self.url(),
            "%s: broke off at 600 of 1000 bytes (the stream ended early); resuming in 4 s, try 3 of 8" % self.url()])
        self.assertEqual(self.sleeps.call_args_list, [mock.call(2.0), mock.call(4.0)])
        self.assertTrue(self.notes[-1].endswith("done, 0.0 GiB, sha256 checked"), self.notes)

    def test_a_connection_that_is_reset_twice_is_resumed_by_itself(self):
        self.fake.cuts, self.fake.reset = [300, 300], True
        self.assertEqual(self.download(), self.dest)
        self.assertEqual(self.read(self.dest), self.data)  # the sha256 of the whole file was checked at the end
        self.assertFalse(os.path.exists(self.dest + ".part"))
        retries = self.retry_notes()
        self.assertEqual(len(retries), 2, self.notes)
        for note, pause, attempt in zip(retries, (2, 4), (2, 3)):
            self.assertRegex(note, r"^%s: broke off at \d+ of 1000 bytes \(.*Connection reset by peer.*\); resuming in %d s, try %d of 8$" % (re.escape(self.url()), pause, attempt))
        self.assertEqual(self.sleeps.call_args_list, [mock.call(2.0), mock.call(4.0)])

    def test_a_request_that_cannot_connect_is_a_broken_attempt_too(self):
        real, calls = hf._open, []

        def flaky(url, headers=None):
            calls.append(headers)
            if len(calls) == 1:
                raise hf.HfError("%s: <urlopen error [Errno 111] Connection refused>" % url) from urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
            return real(url, headers)

        with mock.patch.object(hf, "_open", flaky):
            self.assertEqual(self.download(), self.dest)
        self.assertEqual(self.read(self.dest), self.data)
        self.assertEqual(self.retry_notes(), ["%s: broke off at 0 of 1000 bytes (<urlopen error [Errno 111] Connection refused>); resuming in 2 s, try 2 of 8" % self.url()])

    def test_a_download_that_always_breaks_off_raises_after_eight_tries_and_keeps_the_part(self):
        self.fake.cuts = [50] * 20
        with self.assertRaisesRegex(hf.HfError, r"broke off at 400 of 1000 bytes \(the stream ended early\) and 8 tries did not finish it; the part stays, run it again to resume") as caught:
            self.download()
        self.assertEqual(hf.DOWNLOAD_TRIES, 8)
        self.assertTrue(str(caught.exception).startswith(self.url() + ": "))
        self.assertEqual(os.path.getsize(self.dest + ".part"), 400)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.final_range_headers(), [None] + ["bytes=%d-" % (50 * count) for count in range(1, 8)])
        self.assertEqual(len(self.retry_notes()), 7)
        self.assertEqual(len(self.fake.cuts), 12)  # eight requests were made, no more
        self.fake.cuts = []
        self.fake.requests.clear()
        self.download()  # a person who runs it again resumes from the part
        self.assertEqual(self.final_range_headers(), ["bytes=400-"])
        self.assertEqual(self.read(self.dest), self.data)

    def test_the_pauses_double_from_2_s_and_stop_at_60_s(self):
        self.fake.cuts = [10] * 8
        with self.assertRaises(hf.HfError):
            self.download()
        self.assertEqual([call.args[0] for call in self.sleeps.call_args_list], [2, 4, 8, 16, 32, 60, 60])  # no pause after the last try
        self.assertEqual([re.search(r"resuming in (\d+) s, try (\d+) of 8", note).groups() for note in self.retry_notes()],
                         [("2", "2"), ("4", "3"), ("8", "4"), ("16", "5"), ("32", "6"), ("60", "7"), ("60", "8")])

    def test_an_http_error_is_not_a_broken_stream_and_is_not_tried_again(self):
        del self.fake.blobs["%s/resolve/%s/%s" % (REPO, SHA, self.NAME)]
        with self.assertRaisesRegex(hf.HfError, "HTTP 404") as caught:
            self.download()
        self.assertEqual(caught.exception.status, 404)
        self.assertEqual(len(self.fake.requests), 2)  # the resolve and its redirect, once
        self.sleeps.assert_not_called()
        self.assertEqual(self.retry_notes(), [])

    def test_a_part_that_cannot_be_written_is_not_a_broken_stream_and_is_not_tried_again(self):
        with mock.patch.object(hf.os, "fsync", side_effect=OSError(28, "No space left on device")):
            with self.assertRaisesRegex(hf.HfError, r"%s cannot be written: .*No space left on device" % re.escape(self.dest + ".part")):
                self.download()
        self.sleeps.assert_not_called()
        self.assertEqual(len(self.final_range_headers()), 1)

    def test_a_finished_file_is_not_downloaded_again(self):
        self.download()
        self.fake.requests.clear()
        self.assertEqual(self.download(), self.dest)
        self.assertEqual(self.fake.requests, [])

    def test_a_file_that_is_not_the_listed_one_is_refused_and_left_as_it_is(self):
        os.makedirs(os.path.dirname(self.dest))
        for content in (b"y" * len(self.data), b"y" * (len(self.data) + 1), b""):  # the listed size with other bytes, another size, no bytes at all
            with open(self.dest, "wb") as handle:
                handle.write(content)
            with self.assertRaisesRegex(hf.HfError, "it is not replaced"):
                self.download()
            self.assertEqual(self.read(self.dest), content)
            self.assertFalse(os.path.exists(self.dest + ".part"))
            self.assertEqual(self.fake.requests, [])
        with open(self.dest, "wb") as handle:
            handle.write(b"y" * len(self.data))
        with self.assertRaisesRegex(hf.HfError, "another sha256 .*%s" % self.sha256):
            self.download()
        os.truncate(self.dest, len(self.data) - 1)
        with self.assertRaisesRegex(hf.HfError, r"%d bytes \(the repository lists %d\)" % (len(self.data) - 1, len(self.data))):
            self.download()

    def test_a_directory_or_a_broken_link_at_the_destination_is_refused(self):
        os.makedirs(self.dest)  # a directory where the file goes
        with self.assertRaisesRegex(hf.HfError, "not a regular file"):
            self.download()
        os.rmdir(self.dest)
        os.symlink(os.path.join(self.directory, "nowhere"), self.dest)
        with self.assertRaisesRegex(hf.HfError, "not a regular file"):
            self.download()
        self.assertTrue(os.path.islink(self.dest))
        self.assertEqual(self.fake.requests, [])

    def test_a_refused_destination_keeps_a_part_that_is_there(self):
        self.make_part(b"p" * 10)
        with open(self.dest, "wb") as handle:
            handle.write(b"other")
        with self.assertRaises(hf.HfError):
            self.download()
        self.assertEqual(self.read(self.dest + ".part"), b"p" * 10)
        self.assertEqual(self.read(self.dest), b"other")

    def test_every_request_says_overgear_and_nothing_personal(self):
        self.fake.api["/api/models"] = []
        self.fake.api["/api/models/" + REPO] = {"sha": SHA}
        self.fake.api["/api/models/%s/tree/%s" % (REPO, SHA)] = []
        self.fake.cards["/%s/raw/%s/README.md" % (REPO, SHA)] = "card"
        self.make_part(self.data[:100])
        hf.search("q", base_url=self.fake.url)
        hf.revision(REPO, base_url=self.fake.url)
        hf.files(REPO, SHA, base_url=self.fake.url)
        hf.card_text(REPO, SHA, base_url=self.fake.url)
        hf.cards("q", base_url=self.fake.url)
        with self.assertRaises(gguf.GgufError):  # the bytes of this file are no header
            hf.header(REPO, SHA, self.NAME, len(self.data), base_url=self.fake.url)
        self.download()
        self.assertGreaterEqual(len(self.fake.requests), 9)
        for path, headers in self.fake.requests:
            with self.subTest(path):
                self.assertEqual(headers["user-agent"], "overgear")
                self.assertNotIn("authorization", headers)
                self.assertNotIn("cookie", headers)
                self.assertEqual(set(headers) - {"user-agent", "range", "host", "accept-encoding", "connection"}, set())


class FloorTest(HfTestCase):
    def test_the_floor_refuses_a_download_that_leaves_too_little(self):
        free, need = 100 * 2**30, 5 * 2**30
        with mock.patch("overgear.hf.shutil.disk_usage", return_value=DISK(10 * free, 0, free)):
            with self.assertRaisesRegex(hf.HfError, "GiB") as caught:
                hf.free_floor_check(self.directory, need, floor_bytes=free - need + 1)
            self.assertIn("floor", str(caught.exception))
            hf.free_floor_check(self.directory, need, floor_bytes=free - need)
        hf.free_floor_check(self.directory, 1, floor_bytes=0)  # the real disk, whatever else fills it

    def test_the_floor_is_60_gib_and_names_it(self):
        self.assertEqual(hf.FREE_FLOOR_BYTES, 60 * 2**30)
        with mock.patch("overgear.hf.shutil.disk_usage", return_value=DISK(0, 0, 100 * 2**30)):
            with self.assertRaisesRegex(hf.HfError, r"40\.0 GiB free after the download, under the floor of 60 GiB"):
                hf.free_floor_check(self.directory, 60 * 2**30)
            hf.free_floor_check(self.directory, 40 * 2**30)

    def test_a_destination_that_does_not_exist_yet_is_read_from_its_nearest_parent(self):
        seen = []
        with mock.patch("overgear.hf.shutil.disk_usage", side_effect=lambda path: seen.append(path) or DISK(0, 0, 2**50)):
            hf.free_floor_check(os.path.join(self.directory, "models", "not", "yet"), 1)
        self.assertEqual(seen, [os.path.abspath(self.directory)])


if __name__ == "__main__":
    unittest.main()
