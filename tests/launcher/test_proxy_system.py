import json
import unittest

from firemine import proxy


def converted(path, request):
    return json.loads(proxy.late_system_to_user(path, json.dumps(request).encode()))


def text(t):
    return [{"type": "text", "text": t}]


SYSTEM = [{"type": "text", "text": "You are Claude Code."}]


def claude_code_request(turns):
    """A Claude Code session's request after `turns` tool calls, in the shape it sends: its environment as a system
    message after the first user message, then a tool call, its result and a reminder with the tokens left per turn."""
    messages = [{"role": "user", "content": text("Read calc.py")},
                {"role": "system", "content": text("# Environment\n<total_tokens>15000000 tokens left</total_tokens>")}]
    for k in range(turns):
        messages += [{"role": "assistant", "content": [{"type": "thinking", "thinking": "t%d" % k, "signature": "s"},
                                                       {"type": "tool_use", "id": "c%d" % k, "name": "Read",
                                                        "input": {"file_path": "calc.py"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c%d" % k, "content": "x"}]},
                     {"role": "system", "content": text("<total_tokens>%d tokens left</total_tokens>" % (14980000 - k))}]
    return {"model": "m", "system": SYSTEM, "messages": messages}


class LateSystemMessagesTest(unittest.TestCase):
    def test_claude_codes_late_system_messages_become_user_messages_in_place(self):
        request = claude_code_request(2)
        out = converted("/v1/messages", request)
        self.assertEqual(out["system"], SYSTEM)                       # the system prompt is not touched
        self.assertEqual([m["role"] for m in out["messages"]],
                         ["user", "user", "assistant", "user", "user", "assistant", "user", "user"])
        self.assertEqual([m["content"] for m in out["messages"]], [m["content"] for m in request["messages"]])
        self.assertEqual(converted("/v1/messages", {"messages": [{"role": "user", "content": "x"},
                                                                 {"role": "system", "content": "late"}]})["messages"],
                         [{"role": "user", "content": "x"}, {"role": "user", "content": "late"}])  # a string content

    def test_each_request_of_a_session_starts_with_the_one_before(self):
        # what the prompt caches reuse: the system prompt and every earlier message stay as they were sent before
        for turns in range(3):
            before, after = (converted("/v1/messages", claude_code_request(n)) for n in (turns, turns + 1))
            self.assertEqual(after["system"], before["system"])
            self.assertEqual(after["messages"][:len(before["messages"])], before["messages"])

    def test_the_sampling_settings_pass_every_rewrite(self):
        sampling = {"temperature": 1.0, "top_p": 0.95, "min_p": 0, "top_k": 40, "seed": 7}
        body = json.dumps({**claude_code_request(1), **sampling, "output_config": {"effort": "xhigh"}, "strata_x": 1}).encode()
        body, dropped = proxy.without_engine_keys(body)
        body = proxy.effort_to_template("/v1/messages", proxy.late_system_to_user("/v1/messages", body), ["low", "high", "max"])
        self.assertEqual(dropped, ["strata_x"])
        self.assertEqual({key: json.loads(body)[key] for key in sampling}, sampling)

    def test_leading_system_messages_and_other_requests_are_left_alone(self):
        raw = json.dumps({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}).encode()
        self.assertIs(proxy.late_system_to_user("/v1/chat/completions", raw), raw)
        self.assertIs(proxy.late_system_to_user("/v1/embeddings", raw), raw)
        self.assertEqual(proxy.late_system_to_user("/v1/messages", b"not json"), b"not json")
        raw = json.dumps({"messages": [{"role": "user", "content": "u"}, "not a message"]}).encode()
        self.assertIs(proxy.late_system_to_user("/v1/messages", raw), raw)
        # every leading system or developer message stays, however many; only the ones after them change
        out = converted("/v1/chat/completions", {"messages": [{"role": "system", "content": "s1"},
                                                              {"role": "developer", "content": "s2"},
                                                              {"role": "user", "content": "u"},
                                                              {"role": "system", "content": "late"}]})
        self.assertEqual([m["role"] for m in out["messages"]], ["system", "developer", "user", "user"])

    def test_openai_dialect_late_system_and_developer_messages_become_user_messages_in_place(self):
        out = converted("/v1/chat/completions", {"messages": [{"role": "system", "content": "s"},
                                                              {"role": "user", "content": "u"},
                                                              {"role": "developer", "content": "late"}]})
        self.assertEqual(out["messages"], [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                                           {"role": "user", "content": "late"}])
        out = converted("/v1/chat/completions", {"messages": [{"role": "user", "content": "u"},
                                                              {"role": "system", "content": "late", "name": "hook"}]})
        self.assertEqual(out["messages"], [{"role": "user", "content": "u"},
                                           {"role": "user", "content": "late", "name": "hook"}])


class EffortTest(unittest.TestCase):
    """The effort of Claude Code in the words of the chat template of the model that answers (`efforts.words`), in the two places that say it. The pinned
    llama.cpp puts `output_config.effort` over `chat_template_kwargs.reasoning_effort` and refuses a word that the template rejects."""

    def mapped(self, request, words, path="/v1/messages"):
        return json.loads(proxy.effort_to_template(path, json.dumps(request).encode(), words))

    def test_claude_codes_effort_becomes_a_word_that_the_template_knows(self):
        for words, table in ((["low", "medium", "xhigh"], (("low", "low"), ("medium", "medium"), ("high", "xhigh"), ("xhigh", "xhigh"), ("max", "xhigh"))),
                             (["low", "high", "max"], (("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max"), ("MAX", "max"))),
                             (["low", "medium", "high", "xhigh"], (("medium", "medium"), ("high", "high"), ("max", "xhigh")))):
            for given, wanted in table:
                out = self.mapped({"model": "m", "output_config": {"effort": given, "format": {"type": "text"}}}, words)
                self.assertEqual(out, {"model": "m", "output_config": {"effort": wanted, "format": {"type": "text"}},
                                       "chat_template_kwargs": {"reasoning_effort": wanted}}, (words, given))
        out = self.mapped({"output_config": {"effort": "medium"}, "chat_template_kwargs": {"x": 1}}, ["low", "high", "max"])
        self.assertEqual(out["chat_template_kwargs"], {"x": 1, "reasoning_effort": "high"})

    def test_a_template_with_no_words_gets_no_key(self):
        """It says nothing about an effort, or no registered model is served: the request goes on as the client wrote it."""
        raw = json.dumps({"model": "m", "output_config": {"effort": "high"}}).encode()
        self.assertIs(proxy.effort_to_template("/v1/messages", raw, []), raw)

    def test_a_request_with_no_effort_sends_none_so_the_template_keeps_its_default(self):
        for request in ({"model": "m"}, {"model": "m", "output_config": {}}, {"model": "m", "output_config": {"effort": "bogus"}},
                        {"model": "m", "output_config": {"effort": None}}):
            raw = json.dumps(request).encode()
            self.assertIs(proxy.effort_to_template("/v1/messages", raw, ["low", "high", "max"]), raw)

    def test_a_request_for_no_thinking_keeps_its_word(self):
        """`none` turns the thinking off in the engine itself: the nearest word of a template that has none would turn it on."""
        for effort in ("none", "off", "None"):
            raw = json.dumps({"output_config": {"effort": effort}}).encode()
            for words in (["low", "high", "max"], ["none", "low", "high"]):
                self.assertIs(proxy.effort_to_template("/v1/messages", raw, words), raw)

    def test_a_request_that_sets_its_own_word_or_goes_to_another_route_is_left_alone(self):
        words = ["low", "high", "max"]
        for request, path in (({"output_config": {"effort": "low"}, "chat_template_kwargs": {"reasoning_effort": "medium", "x": 1}}, "/v1/messages"),
                              ({"output_config": {"effort": "medium"}}, "/v1/chat/completions")):
            raw = json.dumps(request).encode()
            self.assertIs(proxy.effort_to_template(path, raw, words), raw)
        for raw in (b"not json", b'{"effort": ', b'["effort"]', b'{"output_config": "effort"}', b'{"output_config": {"effort": "low"}, "chat_template_kwargs": 1}'):
            self.assertIs(proxy.effort_to_template("/v1/messages", raw, words), raw)

    def test_a_request_names_an_effort_only_on_the_messages_route_with_the_word_in_its_body(self):
        asks = proxy.names_effort
        self.assertTrue(asks("/v1/messages", b'{"output_config": {"effort": "low"}}'))
        self.assertTrue(asks("/v1/messages?beta=true", b'{"output_config": {"effort": "low"}}'))
        self.assertFalse(asks("/v1/messages", b'{"model": "m"}'))
        self.assertFalse(asks("/v1/chat/completions", b'{"output_config": {"effort": "low"}}'))
        self.assertFalse(asks("/v1/messages", b""))
        self.assertFalse(asks("/v1/messages", None))


if __name__ == "__main__":
    unittest.main()


class EngineKeysTest(unittest.TestCase):
    """A top-level key that begins with `strata_` is the engine's own setting, which only the launcher may set. The proxy drops them from every request body."""

    def dropped(self, request):
        body, names = proxy.without_engine_keys(json.dumps(request).encode())
        return json.loads(body), names

    def test_every_top_level_key_that_begins_with_strata_is_dropped(self):
        request = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "strata_hy4_images": ["/home/user/a.png"], "strata_anything": 1,
                   "strata_": None, "temperature": 0.2}
        body, names = self.dropped(request)
        self.assertEqual(body, {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.2})
        self.assertEqual(names, ["strata_hy4_images", "strata_anything", "strata_"])

    def test_a_value_goes_with_its_key(self):
        body, names = self.dropped({"model": "m", "strata_hy4_images": ["a b", "c"]})
        self.assertEqual((body, names), ({"model": "m"}, ["strata_hy4_images"]))
        raw, _ = proxy.without_engine_keys(json.dumps({"strata_hy4_images": ["a b"]}).encode())
        self.assertNotIn(b"a b", raw)

    def test_a_key_written_with_escapes_is_found_too(self):
        raw = b'{"model": "m", "\\u0073trata_hy4_images": ["a"], "strat\\u0061_x": 1}'
        body, names = proxy.without_engine_keys(raw)
        self.assertEqual((json.loads(body), names), ({"model": "m"}, ["strata_hy4_images", "strata_x"]))

    def test_a_body_that_the_server_reads_as_json_is_read_the_same_way_here(self):
        """Strata's server does `json.loads(body)` on the bytes: a byte order mark, UTF-16 and UTF-32, and white space before the brace are all JSON to it."""
        text = json.dumps({"model": "m", "strata_hy4_images": ["x"]})
        for given in (b"\xef\xbb\xbf" + text.encode(), text.encode("utf-16"), text.encode("utf-32"), text.encode("utf-16-le"), b" \r\n\t " + text.encode()):
            body, names = proxy.without_engine_keys(given)
            self.assertEqual((json.loads(body), names), ({"model": "m"}, ["strata_hy4_images"]), given[:12])

    def test_only_the_top_level_and_only_that_prefix_are_touched(self):
        request = {"model": "m", "messages": [{"role": "user", "content": "strata_hy4_images", "strata_note": 1}], "metadata": {"strata_run": 2},
                   "strata": 3, "Strata_x": 4, "xstrata_x": 5}
        body, names = self.dropped(request)
        self.assertEqual((body, names), (request, []))

    def test_a_body_without_such_a_key_is_returned_as_it_came(self):
        raw = json.dumps({"model": "m", "messages": []}, indent=3).encode()
        for given in (raw, b"", None, b"not json at all", b"\xff\xfe not utf-8", b'["strata_x"]', b'"strata_x"', b"42", b"null", b'{"strata_x": '):
            body, names = proxy.without_engine_keys(given)
            self.assertIs(body, given)
            self.assertEqual(names, [])
