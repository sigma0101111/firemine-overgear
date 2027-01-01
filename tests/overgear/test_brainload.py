"""Tests of the brain workload's freezing (`overgear.brainload`): requests rebuilt from Claude Code transcripts, written to the lab.

The transcripts are synthetic: a small builder writes the three kinds of entry a real one holds (`api-request-shape`, `api-request-blob`,
`api-request`) and the `assistant` and `user` entries that carry the messages a blob does not, in the shapes that overgear's own exam sessions
left (2026-12-09, Claude Code 2.1.300). Nothing of a real session, and no real file, is in this repository.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import re
import tempfile
import unittest
from unittest import mock

from overgear import brainload, cli, paths, workloads

EPHEMERAL = {"type": "ephemeral"}
BRAIN_ARCH = "qwen4exp"  # the architecture of the model that answered the synthetic sessions: Qwen4-35B-A3B, the brain
PARAMS = {"model": "brain-model", "betas": ["claude-code-20250219", "effort-2025-11-24"], "max_tokens": 32000,
          "thinking": {"type": "adaptive", "display": "omitted"},
          "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}, "output_config": {"effort": "high"}}
SHAPE = {"system": [{"type": "text", "text": "You are an agent."}, {"type": "text", "text": "Work alone, in this tree."}],
         "tools": [{"name": "Read", "description": "Read a file.",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]}


def canonical(value) -> str:
    """What Claude Code hashes: JSON with sorted keys, no spaces, non-ASCII as it is, and a lone surrogate as the escape `\\udXXX` (what the
    well-formed JSON.stringify of JavaScript writes: a lone surrogate has no UTF-8 form)."""
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    return re.sub("[\ud800-\udfff]", lambda lone: "\\u%04x" % ord(lone.group()), text)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def text_message(role: str, text: str) -> dict:
    return {"role": role, "content": [{"type": "text", "text": text}]}


class Session:
    """One synthetic Claude Code session: the lines of its transcript, and the body that each request of it must be rebuilt to."""

    def __init__(self, session_id: str = "s1", source: str = "sdk", params: dict | None = None, shape: dict | None = None):
        self.id, self.source = session_id, source
        self.params, self.shape = copy.deepcopy(params or PARAMS), copy.deepcopy(shape or SHAPE)
        self.entries = [{"type": "queue-operation", "operation": "enqueue", "sessionId": session_id},
                        {"type": "api-request-shape", "sessionId": session_id, "shapeHash": digest(self.shape), "shape": self.shape}]
        self.sent: list = []        # the messages of the last request
        self.bodies: list = []      # for each request, the body as Claude Code sent it: the digest's input, betas included
        self.last_request = None
        self.calls = 0

    def request(self, tail: list, keep: int | None = None) -> None:
        """A request whose messages are the last request's first `keep` (all, by default) and `tail`, a list of (how the transcript holds it,
        message): "blob" is an `api-request-blob` entry, "entries" is left to the `assistant` and `user` entries written before."""
        keep = len(self.sent) if keep is None else keep
        hashes = []
        for how, message in tail:
            hashes.append(digest(message))
            if how == "blob":
                self.entries.append({"type": "api-request-blob", "sessionId": self.id, "hash": digest(message), "message": message})
        self.sent = self.sent[:keep] + [message for _, message in tail]
        marks = [{"path": ["system", 0], "value": EPHEMERAL}, {"path": ["system", 1], "value": EPHEMERAL},
                 {"path": ["messages", len(self.sent) - 1, "content", 0], "value": EPHEMERAL}]
        body = {**copy.deepcopy(self.params), "system": copy.deepcopy(self.shape["system"]), "tools": copy.deepcopy(self.shape["tools"]),
                "messages": copy.deepcopy(self.sent)}
        for mark in marks:
            target = body
            for step in mark["path"]:
                target = target[step]
            target["cache_control"] = mark["value"]
        self.bodies.append(body)
        self.last_request = "request-%d-%s" % (len(self.bodies), self.id)
        self.entries.append({"type": "api-request", "sessionId": self.id, "id": self.last_request, "querySource": self.source,
                             "shapeHash": digest(self.shape), "params": self.params, "keep": keep, "tail": hashes, "cacheControl": marks,
                             "requestDigest": digest(body)})

    def start(self, task: str = "Write the function.") -> None:
        self.entries.append({"type": "user", "sessionId": self.id, "message": {"role": "user", "content": task}})
        self.request([("blob", text_message("user", task)), ("blob", text_message("system", "# Environment\nWorking directory: /lab/code"))])

    def turn(self, calls: int = 2, size: int = 300, result: str | None = None) -> None:
        """The model's answer to the last request (a thinking block and `calls` tool calls, one `assistant` entry each), the tool results (one
        `user` entry each, as a transcript holds them: the next request carries them as one message), and the next request."""
        blocks = [{"type": "thinking", "thinking": "Let me look.", "signature": ""}]
        blocks += [{"type": "tool_use", "id": "call_%d_%d" % (len(self.bodies), number), "name": "Read", "input": {"path": "f%d.py" % number}}
                   for number in range(calls)]
        for index, block in enumerate(blocks):
            self.entries.append({"type": "assistant", "sessionId": self.id, "requestRef": self.last_request, "apiBlockIndex": index,
                                 "message": {"id": "msg_1", "role": "assistant", "model": "brain-model", "content": [block],
                                             "usage": {"output_tokens": 7}}})
        results = [{"tool_use_id": block["id"], "type": "tool_result", "content": result if result is not None else "r" * size, "is_error": False} for block in blocks[1:]]
        for result in results:
            self.entries.append({"type": "user", "sessionId": self.id, "message": {"role": "user", "content": [result]}})
        self.entries.append({"type": "cost-state", "sessionId": self.id, "totalCostUSD": 0})
        self.request([("entries", {"role": "assistant", "content": blocks}), ("entries", {"role": "user", "content": results}),
                      ("blob", text_message("system", "<total_tokens>%d tokens left</total_tokens>" % (1000 - len(self.bodies))))])

    def write(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, self.id + ".jsonl")
        with open(path, "w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(entry) + "\n" for entry in self.entries)
        return path

    def sent_to_the_engine(self, number: int, max_tokens: int | None = None) -> dict:
        """What the frozen file of request `number` (from 0) must hold: the body without `betas`, a system message after the first message as a user message, as the
        launcher's proxy hands it to the engine, and the effort as Claude Code asked for it."""
        body = copy.deepcopy(self.bodies[number])
        del body["betas"]
        for index, message in enumerate(body["messages"]):
            if index > 0 and message["role"] == "system":
                message["role"] = "user"
        if max_tokens:
            body["max_tokens"] = max_tokens
        return body


def session_of(turns: int, size: int = 300, **kwargs) -> Session:
    session = Session(**kwargs)
    session.start()
    for _ in range(turns):
        session.turn(size=size)
    return session


class BrainloadBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.lab = os.path.join(self.tmp, "lab")
        patch = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patch.start()
        self.addCleanup(patch.stop)
        self.projects = os.path.join(self.tmp, "projects")

    def transcript(self, session: Session, project: str = "-lab-code-c1") -> str:
        return session.write(os.path.join(self.projects, project))

    def frozen(self, name: str = "cc") -> list:
        directory = workloads.frozen_dir(name)
        files = sorted(file for file in os.listdir(directory) if file.endswith(".json"))
        found = []
        for file in files:
            with open(os.path.join(directory, file), encoding="utf-8") as stream:
                found.append(json.load(stream))
        return found


class RebuildTest(BrainloadBase):
    def test_freeze_rebuilds_request_bodies(self):
        session = session_of(3)  # four requests: 2, 5, 8 and 11 messages; the first has fewer than 3 and is not frozen
        files = brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)
        self.assertEqual([os.path.basename(file) for file in files], ["01.json", "02.json", "03.json"])
        self.assertEqual(self.frozen(), [session.sent_to_the_engine(number) for number in (1, 2, 3)])
        # the second request carries two tool results the transcript holds as two entries, as one message, and the assistant's blocks in one message
        second = self.frozen()[0]["messages"]
        self.assertEqual([message["role"] for message in second], ["user", "user", "assistant", "user", "user"])  # the late system messages are user messages
        self.assertEqual([block["type"] for block in second[2]["content"]], ["thinking", "tool_use", "tool_use"])
        self.assertEqual([block["type"] for block in second[3]["content"]], ["tool_result", "tool_result"])
        # the cache markers of the request stay where Claude Code put them; the betas are a header, not a field
        self.assertEqual(self.frozen()[0]["messages"][-1]["content"][0]["cache_control"], EPHEMERAL)
        self.assertEqual([block["cache_control"] for block in self.frozen()[0]["system"]], [EPHEMERAL, EPHEMERAL])
        self.assertNotIn("betas", self.frozen()[0])
        # SHA256SUMS freezes them as the workload reads them
        workloads.verify_frozen("cc")
        self.assertEqual([request.label for request in workloads.plan_requests(["cc"], 1, 0, 1)], ["01.json", "02.json", "03.json"])

    def test_a_frozen_body_holds_no_word_of_a_template(self):
        """The effort stays as Claude Code asked for it: an arm that posts the body asks in the words of the model that it measures (`arms._messages_body`). So `cc` and `ccn` of
        the same sessions are the same requests."""
        path = self.transcript(session_of(3))
        brainload.freeze("cc", [path], BRAIN_ARCH, note=lambda text: None)
        brainload.freeze("ccn", [path], "nemochonk", note=lambda text: None)
        for body in self.frozen("cc"):
            self.assertEqual(body["output_config"], {"effort": "high"})
            self.assertNotIn("chat_template_kwargs", body)
        self.assertEqual(self.frozen("ccn"), self.frozen("cc"))
        workloads.verify_frozen("ccn")

    def test_any_architecture_can_be_frozen(self):
        """No table of the templates that somebody has read: a new model's sessions are frozen as they are."""
        files = brainload.freeze("cc", [self.transcript(session_of(3))], "an-architecture-of-tomorrow", note=lambda text: None)
        self.assertEqual(len(files), 3)
        workloads.verify_frozen("cc")

    def test_a_workload_is_frozen_under_the_name_that_its_model_has_figures_under(self):
        path = self.transcript(session_of(3))
        with self.assertRaisesRegex(brainload.BrainloadError, r"the requests of a model of architecture nemochonk are the workload ccn, not cc: "
                                                              r"`workload freeze ccn \.\.\. --arch nemochonk`"):
            brainload.freeze("cc", [path], "nemochonk", note=lambda text: None)
        with self.assertRaisesRegex(brainload.BrainloadError, r"of architecture qwen4exp are the workload cc, not ccn"):
            brainload.freeze("ccn", [path], BRAIN_ARCH, note=lambda text: None)
        self.assertFalse(os.path.exists(workloads.frozen_dir("cc")) or os.path.exists(workloads.frozen_dir("ccn")))

    def test_the_architecture_must_be_named(self):
        path = self.transcript(session_of(2))
        for arch in ("", "  ", None, 4):
            with self.subTest(arch=arch), self.assertRaisesRegex(brainload.BrainloadError, "names no architecture"):
                brainload.freeze("cc", [path], arch, note=lambda text: None)
        self.assertFalse(os.path.exists(workloads.frozen_dir("cc")))

    def test_the_sums_are_the_format_of_sha256sum_over_the_files(self):
        brainload.freeze("cc", [self.transcript(session_of(2))], BRAIN_ARCH, note=lambda text: None)
        directory = workloads.frozen_dir("cc")
        with open(os.path.join(directory, "SHA256SUMS"), encoding="utf-8") as stream:
            lines = stream.read().splitlines()
        self.assertEqual(len(lines), 2)
        for line, name in zip(lines, ("01.json", "02.json")):
            with open(os.path.join(directory, name), "rb") as stream:
                self.assertEqual(line, "%s  %s" % (hashlib.sha256(stream.read()).hexdigest(), name))

    def test_a_request_that_does_not_match_its_digest_is_refused_and_nothing_is_written(self):
        session = session_of(2)
        blob = next(entry for entry in session.entries if entry["type"] == "api-request-blob" and entry["message"]["role"] == "system")
        blob["message"]["content"][0]["text"] += " (edited)"  # a message that is not the one the digest was made of
        with self.assertRaisesRegex(brainload.BrainloadError, r"s1\.jsonl: request 1 does not rebuild: its digest differs"):
            brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)
        self.assertFalse(os.path.exists(workloads.frozen_dir("cc")))

    def test_a_message_the_transcript_does_not_hold_is_refused(self):
        session = session_of(2)
        session.entries = [entry for entry in session.entries if entry["type"] != "assistant"]  # the assistant's blocks are gone
        with self.assertRaisesRegex(brainload.BrainloadError, r"request 2: message [0-9a-f]{12} is in no entry of the transcript"):
            brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)

    def test_a_transcript_with_no_digest_to_check_against_is_refused(self):
        session = session_of(2)
        for entry in session.entries:
            entry.pop("requestDigest", None)
        with self.assertRaisesRegex(brainload.BrainloadError, "has no requestDigest"):
            brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)

    def test_a_request_that_keeps_more_than_there_was_is_refused(self):
        session = session_of(2)
        next(entry for entry in session.entries if entry["type"] == "api-request" and entry["keep"] == 5)["keep"] = 9
        with self.assertRaisesRegex(brainload.BrainloadError, "keeps 9 messages of a request that had 5"):
            brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)

    def test_a_line_that_is_not_json_is_refused_with_its_number(self):
        path = self.transcript(session_of(1))
        with open(path, "a", encoding="utf-8") as stream:
            stream.write("{not json\n")
        with self.assertRaisesRegex(brainload.BrainloadError, r"s1\.jsonl: line \d+ is not JSON"):
            brainload.freeze("cc", [path], BRAIN_ARCH, note=lambda text: None)

    def test_each_chain_of_requests_follows_its_own_previous_request(self):
        """A request of another `querySource` between two requests of the main chain (a subagent's) is not the previous request of the second."""
        main = Session("s1")
        main.start()
        main.turn()
        agent = Session("s1", source="agent", shape={"system": [{"type": "text", "text": "You are a subagent."}, {"type": "text", "text": "Be quick."}], "tools": []})
        agent.start("A side task.")
        main.entries += [entry for entry in agent.entries if entry["type"] != "queue-operation"]  # between the main chain's second and third requests
        main.turn()
        files = brainload.freeze("cc", [self.transcript(main)], BRAIN_ARCH, per_session=10, note=lambda text: None)
        self.assertEqual(len(files), 2)  # the main chain's second and third requests; the agent's own has two messages
        self.assertEqual(self.frozen(), [main.sent_to_the_engine(1), main.sent_to_the_engine(2)])


class EncodingTest(BrainloadBase):
    """What a transcript may hold that has no UTF-8 form: a lone surrogate (a JSON escape such as \\ud800, which a JavaScript string can carry), and bytes that
    are not UTF-8 at all. Neither is a crash of the command."""

    def test_a_lone_surrogate_is_rebuilt_hashed_and_frozen_as_the_escape_it_came_as(self):
        session = Session()
        session.start()
        session.turn(result="before \ud800 after")
        session.turn()
        files = brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)
        self.assertEqual(len(files), 2)
        self.assertEqual(self.frozen(), [session.sent_to_the_engine(number) for number in (1, 2)])
        with open(files[0], encoding="utf-8") as stream:
            self.assertIn("before \\ud800 after", stream.read())  # the file is JSON text with the escape, not a half character
        request = workloads.plan_requests(["cc"], 1, 0, 1)[0]
        self.assertIn("\\ud800", request.prompt)
        self.assertEqual(hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(), hashlib.sha256(open(files[0], "rb").read()).hexdigest())

    def test_a_request_whose_digest_was_made_another_way_is_refused_with_its_reason(self):
        session = Session()
        session.start()
        session.turn(result="before \ud800 after")
        for entry, body in zip([entry for entry in session.entries if entry["type"] == "api-request"], session.bodies):
            text = json.dumps(body, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
            entry["requestDigest"] = hashlib.sha256(text.replace("\ud800", "\ufffd").encode("utf-8")).hexdigest()  # a lone surrogate as U+FFFD
        with self.assertRaisesRegex(brainload.BrainloadError, r"s1\.jsonl: request 2 does not rebuild"):
            brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, note=lambda text: None)
        self.assertFalse(os.path.exists(workloads.frozen_dir("cc")))

    def test_a_transcript_that_is_not_utf8_is_refused_with_its_name(self):
        path = self.transcript(session_of(1))
        with open(path, "ab") as stream:
            stream.write(b'{"type": "user", "message": "\xed\xa0\x80"}\n')  # a surrogate written as three bytes: not UTF-8
        with self.assertRaisesRegex(brainload.BrainloadError, r"s1\.jsonl is not UTF-8 text"):
            brainload.freeze("cc", [path], BRAIN_ARCH, note=lambda text: None)


class SelectionTest(BrainloadBase):
    def sizes(self, session: Session) -> list:
        return [len(json.dumps(body, ensure_ascii=False, separators=(",", ":"))) for body in session.bodies]

    def test_freeze_picks_first_middle_last(self):
        session = session_of(10, size=1024)  # eleven requests: 2, 5, ..., 32 messages, each about 1.3 KiB bigger than the last
        sizes = self.sizes(session)
        max_kb = math.ceil(sizes[6] / 1024)  # requests 1 to 6 have at least 3 messages and fit; 7 to 10 do not; 0 has two messages
        self.assertGreater(sizes[7], max_kb * 1024)
        self.assertLessEqual(sizes[6], max_kb * 1024)
        files = brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, max_kb=max_kb, note=lambda text: None)
        self.assertEqual(len(files), 3)
        # eligible: requests 1..6; the first is 1, the middle 1 + 6 // 2 = 4, the last 6
        self.assertEqual(self.frozen(), [session.sent_to_the_engine(number) for number in (1, 4, 6)])
        self.assertEqual([len(body["messages"]) for body in self.frozen()], [5, 14, 20])

    def test_per_session_asks_for_another_number_of_bodies(self):
        session = session_of(10)
        files = brainload.freeze("cc", [self.transcript(session)], BRAIN_ARCH, per_session=2, note=lambda text: None)
        self.assertEqual(len(files), 2)
        self.assertEqual(self.frozen(), [session.sent_to_the_engine(number) for number in (1, 10)])  # the first and the last

    def test_a_session_with_fewer_requests_than_asked_gives_each_once(self):
        files = brainload.freeze("cc", [self.transcript(session_of(2))], BRAIN_ARCH, note=lambda text: None)  # two requests with 3 messages or more
        self.assertEqual(len(files), 2)
        self.assertEqual(len(self.frozen()), 2)

    def test_every_transcript_gives_its_own_and_the_files_are_numbered_through(self):
        first, second = session_of(3, session_id="s1"), session_of(3, session_id="s2", params={**PARAMS, "max_tokens": 4096})
        files = brainload.freeze("cc", [self.transcript(first, "-lab-code-c1"), self.transcript(second, "-lab-code-c2")], BRAIN_ARCH, note=lambda text: None)
        self.assertEqual([os.path.basename(file) for file in files], ["01.json", "02.json", "03.json", "04.json", "05.json", "06.json"])
        self.assertEqual(self.frozen(), [first.sent_to_the_engine(number) for number in (1, 2, 3)] + [second.sent_to_the_engine(number) for number in (1, 2, 3)])
        self.assertEqual([body["max_tokens"] for body in self.frozen()], [32000] * 3 + [4096] * 3)

    def test_a_transcript_in_which_no_request_qualifies_refuses_and_writes_nothing(self):
        with self.assertRaisesRegex(brainload.BrainloadError, r"s1\.jsonl: no request has at least 3 messages and at most 120 KiB"):
            brainload.freeze("cc", [self.transcript(session_of(0))], BRAIN_ARCH, note=lambda text: None)
        self.assertFalse(os.path.exists(os.path.join(self.lab, "workloads")))

    def test_the_note_says_what_was_taken_from_each_transcript(self):
        lines = []
        brainload.freeze("cc", [self.transcript(session_of(5))], BRAIN_ARCH, note=lines.append)
        text = "\n".join(lines)
        self.assertIn("s1.jsonl: 6 requests, 5 qualify (3 messages or more, at most 120 KiB); frozen: request 2, 4, 6 as bodies 1-3", text)
        self.assertIn("3 bodies frozen as workload cc in %s" % workloads.frozen_dir("cc"), text)


class FreezeRefusalTest(BrainloadBase):
    def snapshot(self) -> dict:
        directory = workloads.frozen_dir("cc")
        found = {}
        for name in os.listdir(directory):
            with open(os.path.join(directory, name), "rb") as stream:
                found[name] = stream.read()
        return found

    def test_freeze_refuses_an_existing_workload(self):
        path = self.transcript(session_of(2))
        brainload.freeze("cc", [path], BRAIN_ARCH, note=lambda text: None)
        before = self.snapshot()
        with self.assertRaisesRegex(brainload.BrainloadError, r"workload cc is frozen already .*never written over"):
            brainload.freeze("cc", [path], BRAIN_ARCH, note=lambda text: None)
        self.assertEqual(self.snapshot(), before)

    def test_a_name_that_is_no_workload_of_frozen_requests_is_refused(self):
        path = self.transcript(session_of(2))
        with self.assertRaisesRegex(brainload.BrainloadError, r"workload 'w2' is not a workload of frozen requests \(cc, ccn\)"):
            brainload.freeze("w2", [path], BRAIN_ARCH, note=lambda text: None)
        with self.assertRaisesRegex(brainload.BrainloadError, "workload 'nope' is not a workload of frozen requests"):
            brainload.freeze("nope", [path], BRAIN_ARCH, note=lambda text: None)

    def test_no_transcript_and_a_missing_one_are_refused(self):
        with self.assertRaisesRegex(brainload.BrainloadError, "names no transcript"):
            brainload.freeze("cc", [], BRAIN_ARCH, note=lambda text: None)
        with self.assertRaises(OSError):
            brainload.freeze("cc", [os.path.join(self.projects, "missing.jsonl")], BRAIN_ARCH, note=lambda text: None)
        self.assertFalse(os.path.exists(os.path.join(self.lab, "workloads")))

    def test_a_per_session_or_a_size_that_is_not_a_whole_number_is_refused(self):
        path = self.transcript(session_of(2))
        for options in ({"per_session": 0}, {"max_kb": 0}, {"per_session": 1.5}):
            with self.subTest(options), self.assertRaisesRegex(brainload.BrainloadError, "whole number"):
                brainload.freeze("cc", [path], BRAIN_ARCH, note=lambda text: None, **options)


class CommandTest(BrainloadBase):
    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["workload", "freeze", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_the_command_freezes_and_says_where(self):
        path = self.transcript(session_of(3))
        code, out, err = self.run_command("cc", path, "--arch", BRAIN_ARCH)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("3 bodies frozen as workload cc", out)
        self.assertIn(workloads.frozen_dir("cc"), out)
        self.assertEqual(len(self.frozen()), 3)

    def test_the_options_reach_freeze(self):
        path = self.transcript(session_of(10))
        code, out, err = self.run_command("cc", path, "--arch", BRAIN_ARCH, "--per-session", "2", "--max-kb", "50")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(self.frozen()), 2)

    def test_a_refusal_is_one_line_and_exit_1(self):
        path = self.transcript(session_of(3))
        self.run_command("cc", path, "--arch", BRAIN_ARCH)
        code, out, err = self.run_command("cc", path, "--arch", BRAIN_ARCH)
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: workload cc is frozen already")
        self.assertEqual(err.count("\n"), 1)

    def test_a_missing_transcript_is_one_line_and_exit_1(self):
        code, out, err = self.run_command("cc", os.path.join(self.projects, "missing.jsonl"), "--arch", BRAIN_ARCH)
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: .*missing\.jsonl")

    def test_the_architecture_of_the_model_that_answered_is_asked_for(self):
        path = self.transcript(session_of(3))
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as raised:
            cli.main(["workload", "freeze", "cc", path])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--arch", err.getvalue())
        self.assertFalse(os.path.exists(workloads.frozen_dir("cc")))
        code, out, err = self.run_command("ccn", path, "--arch", "nemochonk")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(self.frozen("ccn")), 3)

    def test_the_module_is_registered(self):
        self.assertIn("brainload", cli.MODULES)


if __name__ == "__main__":
    unittest.main()
