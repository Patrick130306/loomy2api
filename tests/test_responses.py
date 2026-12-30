"""Tests for the Responses API <-> Chat Completions bridge."""

from __future__ import annotations

import json
import time
import unittest

from loomy2api import responses as resp_api
from loomy2api.responses_tools import ToolIndex
from tests.test_gateway import _Harness, _tiny_png_b64


def _chunk(delta=None, finish=None, index=0, **extra):
    choice = {"index": index, "delta": delta or {}}
    if finish is not None:
        choice["finish_reason"] = finish
    payload = {"choices": [choice]}
    payload.update(extra)
    return payload


def _tool_delta(index, id=None, name=None, arguments=None):
    call = {"index": index, "function": {}}
    if id is not None:
        call["id"] = id
    if name is not None:
        call["function"]["name"] = name
    if arguments is not None:
        call["function"]["arguments"] = arguments
    return {"tool_calls": [call]}


class ResponsesUnitTest(unittest.TestCase):
    def test_request_conversion_messages_tools_and_custom(self):
        req = {
            "model": "deepseek-v4.1-flash-1214",
            "instructions": "Be helpful",
            "input": [
                {"type": "message", "role": "developer",
                 "content": [{"type": "input_text", "text": "Base instructions"}]},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "hello"}]},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "hi"}]},
                {"type": "function_call", "call_id": "call_1", "name": "shell",
                 "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call_output", "call_id": "call_1",
                 "output": "file.txt"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "again"}]},
            ],
            "tools": [
                {"type": "function", "name": "shell", "description": "run",
                 "parameters": {"type": "object",
                                "properties": {"cmd": {"type": "string"}}}},
                {"type": "custom", "name": "apply_patch", "description": "patch",
                 "format": {"type": "grammar", "syntax": "lark",
                            "definition": "start: /.+/"}},
                {"type": "web_search"},
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "max_output_tokens": 123,
            "stream": False,
        }
        payload, meta = resp_api.responses_to_chat(req)
        messages = payload["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "Be helpful"})
        # CLIProxyAPI keeps developer/system messages in place instead of
        # collapsing every instruction into one leading system message.
        self.assertEqual(messages[1], {"role": "developer",
                                       "content": "Base instructions"})
        self.assertEqual(messages[2], {"role": "user", "content": "hello"})
        assistant = messages[3]
        self.assertEqual(assistant["content"], "hi")
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "shell")
        self.assertEqual(messages[4], {"role": "tool", "tool_call_id": "call_1",
                                       "content": "file.txt"})
        self.assertEqual(messages[5], {"role": "user", "content": "again"})
        self.assertEqual(payload["max_tokens"], 123)
        self.assertTrue(payload["parallel_tool_calls"])
        self.assertEqual(payload["tool_choice"], "auto")
        names = [t["function"]["name"] for t in payload["tools"]]
        self.assertEqual(names, ["shell", "apply_patch"])
        custom = payload["tools"][1]["function"]
        self.assertEqual(custom["parameters"]["required"], ["input"])
        self.assertIn("apply_patch", meta["custom_names"])

    def test_images_in_user_message_and_tool_output(self):
        data_url = "data:image/png;base64," + _tiny_png_b64()
        req = {
            "model": "m",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": data_url},
                ]},
                {"type": "function_call", "call_id": "c1", "name": "view_image",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": [
                    {"type": "input_text", "text": "shot"},
                    {"type": "input_image", "image_url": data_url},
                ]},
            ],
            "stream": False,
        }
        payload, _meta = resp_api.responses_to_chat(req)
        parts = payload["messages"][0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "look"})
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertEqual(parts[1]["image_url"]["url"], data_url)
        # tool result text + a following user turn carrying the image
        self.assertEqual(payload["messages"][2]["role"], "tool")
        self.assertEqual(payload["messages"][2]["content"], "shot")
        self.assertEqual(payload["messages"][3]["role"], "user")
        self.assertEqual(payload["messages"][3]["content"][0],
                         {"type": "text", "text": "[image]"})
        self.assertEqual(payload["messages"][3]["content"][1]["type"],
                         "image_url")

    def test_reasoning_is_replayed_on_assistant_tool_call(self):
        req = {
            "model": "m",
            "input": [
                {"type": "reasoning",
                 "summary": [{"type": "summary_text", "text": "thinking"}]},
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            ],
            "stream": False,
        }
        payload, _meta = resp_api.responses_to_chat(req)
        assistant = payload["messages"][0]
        self.assertEqual(assistant["role"], "assistant")
        self.assertEqual(assistant["reasoning_content"], "thinking")
        self.assertEqual(assistant["tool_calls"][0]["id"], "c1")

    def test_chat_to_response_text_reasoning_and_tool_items(self):
        chat = {
            "id": "chatcmpl-1",
            "model": "m",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning_content": "thought",
                    "tool_calls": [
                        {"id": "call_a", "type": "function",
                         "function": {"name": "shell",
                                      "arguments": "{\"cmd\":\"ls\"}"}},
                        {"id": "call_b", "type": "function",
                         "function": {"name": "apply_patch",
                                      "arguments": "{\"input\":\"*** Begin Patch\"}"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4,
                      "total_tokens": 14,
                      "completion_tokens_details": {"reasoning_tokens": 2}},
        }
        meta = {"response_id": "resp_x",
                "custom_names": {"apply_patch"},
                "tool_map": {"apply_patch": {"name": "apply_patch",
                                             "namespace": None, "custom": True}}}
        obj = resp_api.chat_to_response(chat, "m", meta)
        self.assertEqual(obj["id"], "resp_x")
        self.assertEqual(obj["status"], "completed")
        types = [item["type"] for item in obj["output"]]
        self.assertEqual(types, ["reasoning", "message", "function_call",
                                 "custom_tool_call"])
        self.assertEqual(obj["output"][1]["content"][0]["text"], "done")
        self.assertEqual(obj["output"][2]["call_id"], "call_a")
        self.assertEqual(obj["output"][3]["input"], "*** Begin Patch")
        self.assertEqual(obj["usage"]["input_tokens"], 10)
        self.assertEqual(obj["usage"]["output_tokens"], 4)
        self.assertEqual(obj["usage"]["output_tokens_details"]["reasoning_tokens"], 2)
        self.assertFalse(obj["end_turn"])

    def test_stream_translator_text_reasoning_and_custom_tool(self):
        meta = {"response_id": "resp_s",
                "custom_names": {"apply_patch"},
                "tool_map": {"apply_patch": {"name": "apply_patch",
                                             "namespace": None, "custom": True}}}
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += list(tr.feed({"choices": [{"delta": {
            "reasoning_content": "think "}}]}))
        events += list(tr.feed({"choices": [{"delta": {"content": "hello"}}]}))
        events += list(tr.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1",
             "function": {"name": "apply_patch", "arguments": ""}}]}}]}))
        events += list(tr.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "{\"input\":\"*** Begin"}}]}}]}))
        events += list(tr.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": " Patch\"}"}}]}}]}))
        events += list(tr.feed({"choices": [],
                                "usage": {"prompt_tokens": 2,
                                          "completion_tokens": 3}}))
        events += list(tr.finish())

        names = [name for name, _data in events]
        self.assertIn("response.created", names)
        self.assertIn("response.reasoning_summary_text.delta", names)
        self.assertIn("response.output_text.delta", names)
        self.assertIn("response.custom_tool_call_input.done", names)
        done_items = [data["item"] for name, data in events
                      if name == "response.output_item.done"]
        self.assertEqual([i["type"] for i in done_items],
                         ["reasoning", "message", "custom_tool_call"])
        self.assertEqual(done_items[2]["call_id"], "call_1")
        self.assertEqual(done_items[2]["input"], "*** Begin Patch")
        completed = [data["response"] for name, data in events
                     if name == "response.completed"][-1]
        self.assertEqual(completed["id"], "resp_s")
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["usage"]["input_tokens"], 2)
        self.assertEqual(completed["usage"]["output_tokens"], 3)
        self.assertFalse(completed["end_turn"])


class ResponsesRequestPortedTest(unittest.TestCase):
    """Scenarios ported from CLIProxyAPI's Responses request translator tests."""

    def _convert(self, req):
        return resp_api.responses_to_chat(req)

    def test_sequential_function_calls_merge_into_one_assistant(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{\"cmd\":\"a\"}"},
                {"type": "function_call", "call_id": "c2", "name": "shell",
                 "arguments": "{\"cmd\":\"b\"}"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual([tc["id"] for tc in messages[0]["tool_calls"]],
                         ["c1", "c2"])

    def test_split_function_calls_when_interrupted(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "interrupt"}]},
                {"type": "function_call", "call_id": "c2", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c2",
                 "output": "ok"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "user", "assistant", "tool"])
        self.assertEqual(messages[0]["tool_calls"][0]["id"], "c1")
        self.assertEqual(messages[2]["tool_calls"][0]["id"], "c2")

    def test_defaults_empty_function_arguments(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": ""},
                {"type": "function_call", "call_id": "c2", "name": "shell"},
            ],
        })
        calls = payload["messages"][0]["tool_calls"]
        self.assertEqual(calls[0]["function"]["arguments"], "{}")
        self.assertEqual(calls[1]["function"]["arguments"], "{}")

    def test_message_deferred_until_tool_output(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text",
                              "text": "Approved command prefix saved"}]},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "ok"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "next"}]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "tool", "user", "user"])
        self.assertEqual(messages[1]["tool_call_id"], "c1")
        self.assertEqual(messages[2]["content"],
                         "Approved command prefix saved")

    def test_incomplete_tool_calls_do_not_defer_messages(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "shell",
                 "arguments": "{}"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "between"}]},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "one"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "after"}]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "user", "tool", "user"])
        self.assertEqual(messages[1]["content"], "between")

    def test_duplicate_call_id_does_not_reorder(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "dup", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call", "call_id": "dup", "name": "shell",
                 "arguments": "{}"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "between"}]},
                {"type": "function_call_output", "call_id": "dup",
                 "output": "done"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "after"}]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "user", "tool", "user"])

    def test_multiple_outputs_without_id_do_not_guess_or_reorder(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "alpha",
                 "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "beta",
                 "arguments": "{}"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "reminder"}]},
                {"type": "function_call_output", "output": "output X"},
                {"type": "function_call_output", "output": "output Y"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "user", "user", "user"])
        self.assertEqual(messages[1]["content"], "reminder")
        self.assertEqual(messages[2]["content"], "output X")
        self.assertEqual(messages[3]["content"], "output Y")

    def test_mixed_missing_and_explicit_parallel_outputs(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "alpha",
                 "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "beta",
                 "arguments": "{}"},
                {"type": "function_call_output", "output": "first"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "second"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "tool", "tool"])
        self.assertEqual(messages[1]["tool_call_id"], "c2")
        self.assertEqual(messages[1]["content"], "first")
        self.assertEqual(messages[2]["tool_call_id"], "c1")
        self.assertEqual(messages[2]["content"], "second")

    def test_missing_id_output_defers_message_until_output(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "Approved"}]},
                {"type": "function_call_output", "output": "done"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "tool", "user"])
        self.assertEqual(messages[1]["tool_call_id"], "c1")
        self.assertEqual(messages[1]["content"], "done")

    def test_orphan_output_becomes_user_message(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call_output", "call_id": "ghost",
                 "output": "orphan text"},
                {"type": "function_call_output", "call_id": "ghost2",
                 "output": ""},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "hi"}]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "user"])
        self.assertEqual(messages[0]["content"], "orphan text")
        self.assertEqual(messages[1]["content"], "hi")

    def test_reasoning_merge_and_followup_fallback(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "reasoning",
                 "summary": [{"type": "summary_text", "text": "first"}]},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "working"}],
                 "reasoning_content": "first"},
                {"type": "reasoning",
                 "summary": [{"type": "summary_text", "text": "second"}]},
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "ok"},
                {"type": "function_call", "call_id": "c2", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c2",
                 "output": "ok2"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual(messages[0]["content"], "working")
        self.assertEqual(messages[0]["reasoning_content"], "first\n\nsecond")
        self.assertEqual(messages[0]["tool_calls"][0]["id"], "c1")
        self.assertEqual(messages[2]["reasoning_content"], "first\n\nsecond")
        self.assertEqual(messages[2]["tool_calls"][0]["id"], "c2")

    def test_reasoning_placeholder_and_boundary_reset(self):
        payload, meta = self._convert({
            "model": "m",
            "reasoning": {"effort": "HIGH"},
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "ok"},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "next"}]},
                {"type": "function_call", "call_id": "c2", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c2",
                 "output": "ok"},
            ],
        })
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertTrue(meta["has_reasoning"])
        messages = payload["messages"]
        self.assertEqual(messages[0]["reasoning_content"],
                         "[reasoning unavailable]")
        self.assertEqual(messages[3]["reasoning_content"],
                         "[reasoning unavailable]")

        payload, meta = self._convert({
            "model": "m",
            "reasoning": {"effort": "none"},
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "ok"},
            ],
        })
        self.assertFalse(meta["has_reasoning"])
        # CLIProxyAPI still forwards reasoning.effort="none" verbatim.
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("reasoning_content", payload["messages"][0])

    def test_reasoning_before_user_message(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "hi"}]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "user"])
        self.assertEqual(messages[0]["content"], "")
        self.assertEqual(messages[0]["reasoning_content"],
                         "[reasoning unavailable]")

    def test_namespace_tools_flatten_history_and_choice(self):
        payload, meta = self._convert({
            "model": "m",
            "tools": [{
                "type": "namespace", "name": "editor", "tools": [
                    {"type": "custom", "name": "apply_patch",
                     "description": "patch"},
                    {"type": "function", "name": "update_file",
                     "parameters": {"type": "object", "properties": {}}},
                ],
            }],
            "tool_choice": {"type": "function", "namespace": "editor",
                            "name": "update_file"},
            "input": [
                {"type": "function_call", "call_id": "c1",
                 "namespace": "editor", "name": "update_file",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "ok"},
            ],
        })
        names = [t["function"]["name"] for t in payload["tools"]]
        self.assertEqual(names, ["editor__apply_patch", "editor__update_file"])
        self.assertEqual(payload["tool_choice"],
                         {"type": "function",
                          "function": {"name": "editor__update_file"}})
        self.assertEqual(
            payload["messages"][0]["tool_calls"][0]["function"]["name"],
            "editor__update_file")
        self.assertIn("editor__apply_patch", meta["custom_names"])

        payload, _meta = self._convert({
            "model": "m",
            "tools": [{
                "type": "namespace", "name": "editor", "tools": [
                    {"type": "custom", "name": "apply_patch"},
                ],
            }],
            "input": [
                {"type": "custom_tool_call", "call_id": "c2",
                 "namespace": "editor", "name": "apply_patch",
                 "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "c2",
                 "output": "ok"},
            ],
        })
        call = payload["messages"][0]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "editor__apply_patch")
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"input": "*** Begin Patch"})

    def test_dedupe_tools_additional_and_namespace_collision(self):
        payload, _meta = self._convert({
            "model": "m",
            "tools": [{"type": "function", "name": "shared",
                       "description": "top",
                       "parameters": {"type": "object"}}],
            "input": [
                {"type": "additional_tools", "tools": [
                    {"type": "function", "name": "shared",
                     "description": "dup"},
                    {"type": "function", "name": "extra"},
                ]},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "hi"}]},
            ],
        })
        tools = payload["tools"]
        self.assertEqual([t["function"]["name"] for t in tools],
                         ["shared", "extra"])
        self.assertEqual(tools[0]["function"]["description"], "top")

        payload, meta = self._convert({
            "model": "m",
            "tools": [
                {"type": "function", "name": "editor__apply_patch",
                 "description": "flat", "parameters": {}},
                {"type": "namespace", "name": "editor", "tools": [
                    {"type": "custom", "name": "apply_patch",
                     "description": "custom"},
                ]},
            ],
        })
        self.assertEqual([t["function"]["name"] for t in payload["tools"]],
                         ["editor__apply_patch"])
        self.assertEqual(payload["tools"][0]["function"]["description"], "flat")
        self.assertNotIn("editor__apply_patch", meta["custom_names"])

    def test_long_namespace_tool_names_capped_and_disambiguated(self):
        ns1 = "A" * 9 + "s" * 51
        ns2 = "B" * 9 + "s" * 51
        payload, _meta = self._convert({
            "model": "m",
            "tools": [
                {"type": "namespace", "name": ns1, "tools": [
                    {"type": "function", "name": "apply_patch"}]},
                {"type": "namespace", "name": ns2, "tools": [
                    {"type": "function", "name": "apply_patch"}]},
            ],
        })
        names = [t["function"]["name"] for t in payload["tools"]]
        self.assertEqual(len(names), 2)
        self.assertLessEqual(len(names[0]), 64)
        self.assertLessEqual(len(names[1]), 64)
        self.assertNotEqual(names[0], names[1])
        self.assertTrue(names[0].endswith("apply_patch"))
        self.assertTrue(names[1].endswith("_1"))
        self.assertFalse(names[0].startswith(("_", "-")))

        payload, _meta = self._convert({
            "model": "m",
            "tools": [{"type": "namespace", "name": "ns", "tools": [
                {"type": "function", "name": "mcp__already"}]}],
        })
        self.assertEqual(payload["tools"][0]["function"]["name"],
                         "mcp__already")

    def test_shell_tool_declaration_history_and_choice(self):
        payload, _meta = self._convert({
            "model": "m",
            "tools": [
                {"type": "shell", "environment": {"type": "local"}},
                {"type": "shell", "environment": {"type": "docker"}},
            ],
            "tool_choice": {"type": "shell"},
            "input": [
                {"type": "shell_call", "call_id": "call_1",
                 "environment": {"type": "local"},
                 "action": {"commands": ["ls", "pwd"], "timeout_ms": 1000}},
                {"type": "shell_call_output", "call_id": "call_1",
                 "output": {"output": "a\nb", "truncated": True}},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "next"}]},
            ],
        })
        self.assertEqual(len(payload["tools"]), 1)
        tool = payload["tools"][0]["function"]
        self.assertEqual(tool["name"], "__cpa_local_shell")
        self.assertEqual(tool["parameters"]["required"], ["commands"])
        self.assertFalse(tool["parameters"]["additionalProperties"])
        self.assertEqual(payload["tool_choice"],
                         {"type": "function",
                          "function": {"name": "__cpa_local_shell"}})
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "tool", "user"])
        call = messages[0]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "__cpa_local_shell")
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"commands": ["ls", "pwd"], "timeout_ms": 1000})
        shell_output = json.loads(messages[1]["content"])
        self.assertEqual(shell_output["type"], "shell_call_output")
        self.assertEqual(shell_output["output"]["truncated"], True)

    def test_client_tool_search_declaration_and_history(self):
        payload, _meta = self._convert({
            "model": "m",
            "tools": [
                {"type": "tool_search", "execution": "client",
                 "description": "find tools"},
                {"type": "tool_search", "execution": "server"},
            ],
            "input": [
                {"type": "tool_search_call", "call_id": "call_s",
                 "execution": "client", "arguments": {"query": "git"}},
                {"type": "tool_search_output", "call_id": "call_s",
                 "execution": "client", "status": "completed",
                 "tools": [
                     {"type": "function", "name": "git_status"},
                     {"type": "namespace", "name": "repo", "tools": [
                         {"type": "function", "name": "log"}]},
                 ]},
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "go"}]},
            ],
        })
        self.assertEqual([t["function"]["name"] for t in payload["tools"]],
                         ["tool_search", "git_status", "repo__log"])
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["assistant", "tool", "user"])
        call = messages[0]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "tool_search")
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"query": "git"})
        summary = json.loads(messages[1]["content"])
        self.assertEqual(summary,
                         {"status": "completed",
                          "tools": ["git_status", "repo__log"]})

    def test_tool_output_stringified_image_parts_and_plain_json(self):
        data_url = "data:image/png;base64," + _tiny_png_b64()
        stringified = json.dumps([
            {"type": "input_text", "text": "shot"},
            {"type": "input_image", "image_url": data_url,
             "detail": "original"},
        ])
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1",
                 "name": "view_image", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": stringified},
                {"type": "function_call", "call_id": "c2", "name": "exec",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c2",
                 "output": "[\"file.txt\", \"dir/\"]"},
            ],
        })
        messages = payload["messages"]
        self.assertEqual(messages[1]["role"], "tool")
        self.assertEqual(messages[1]["content"], "shot")
        self.assertEqual(messages[2]["role"], "user")
        self.assertEqual(messages[2]["content"][0],
                         {"type": "text", "text": "[image]"})
        image = messages[2]["content"][1]
        self.assertEqual(image["type"], "image_url")
        self.assertEqual(image["image_url"]["url"], data_url)
        self.assertEqual(image["image_url"]["detail"], "high")
        self.assertEqual(messages[4]["role"], "tool")
        self.assertEqual(messages[4]["content"], "[\"file.txt\", \"dir/\"]")

    def test_tool_output_file_media_and_unsupported(self):
        payload, _meta = self._convert({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "report",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": [
                    {"type": "input_text", "text": "report"},
                    {"type": "input_file", "file_id": "file_1",
                     "filename": "a.pdf"},
                ]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual(messages[1]["content"], "report")
        self.assertEqual(messages[2]["role"], "user")
        self.assertEqual(messages[2]["content"][1],
                         {"type": "file",
                          "file": {"file_id": "file_1", "filename": "a.pdf"}})

        with self.assertRaises(resp_api.UnsupportedContentError) as ctx:
            self._convert({
                "model": "m",
                "input": [
                    {"type": "function_call", "call_id": "c1",
                     "name": "audio", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c1",
                     "output": [{"type": "input_audio",
                                 "input_audio": {"data": "AAA",
                                                 "format": "wav"}}]},
                ],
            })
        self.assertIn("input_audio", str(ctx.exception))

        with self.assertRaises(resp_api.UnsupportedContentError):
            self._convert({
                "model": "m",
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_file", "file_url": "http://x/a.pdf"}]}],
            })
        payload, _meta = self._convert({
            "model": "m",
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "hello"},
                {"type": "input_file", "file_url": "http://x/a.pdf"}]}],
        })
        self.assertEqual(payload["messages"][0]["content"], "hello")

    def test_custom_tool_output_flattens_text(self):
        payload, _meta = self._convert({
            "model": "m",
            "tools": [{"type": "custom", "name": "apply_patch"}],
            "input": [
                {"type": "custom_tool_call", "call_id": "c1",
                 "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "c1",
                 "output": [{"type": "input_text", "text": "a"},
                            {"type": "input_text", "text": "b"}]},
            ],
        })
        messages = payload["messages"]
        self.assertEqual(messages[1]["role"], "tool")
        self.assertEqual(messages[1]["content"], "ab")

    def test_tool_choice_text_format_and_no_tools(self):
        for choice in ("auto", "none", "required"):
            payload, _meta = self._convert({
                "model": "m",
                "tools": [{"type": "function", "name": "run"}],
                "tool_choice": choice,
            })
            self.assertEqual(payload["tool_choice"], choice)

        payload, _meta = self._convert({
            "model": "m",
            "tools": [{"type": "function", "name": "gateway_echo"}],
            "tool_choice": {"type": "function", "name": "gateway_echo"},
        })
        self.assertEqual(payload["tool_choice"],
                         {"type": "function",
                          "function": {"name": "gateway_echo"}})

        payload, _meta = self._convert({
            "model": "m",
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        })
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)
        self.assertNotIn("parallel_tool_calls", payload)

        payload, _meta = self._convert({
            "model": "m",
            "text": {"format": {"type": "json_schema", "name": "out",
                                "strict": True,
                                "schema": {"type": "object"}}},
        })
        self.assertEqual(payload["response_format"], {
            "type": "json_schema",
            "json_schema": {"name": "out", "strict": True,
                            "schema": {"type": "object"}},
        })
        payload, _meta = self._convert({
            "model": "m", "text": {"format": {"type": "json_object"}}})
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        payload, _meta = self._convert({
            "model": "m", "text": {"format": {"type": "text"}}})
        self.assertEqual(payload["response_format"], {"type": "text"})
        payload, _meta = self._convert({
            "model": "m", "max_output_tokens": None})
        self.assertIsNone(payload["max_tokens"])
        payload, _meta = self._convert({"model": "m"})
        self.assertNotIn("max_tokens", payload)

    def test_apply_patch_tool_description_rewritten(self):
        payload, _meta = self._convert({
            "model": "m",
            "tools": [{
                "type": "custom", "name": "apply_patch",
                "description": ("Use this. This is a FREEFORM tool, so do not "
                                "wrap the patch in JSON."),
                "format": {"type": "grammar", "syntax": "lark",
                           "definition": "start: patch\n*** Environment ID: x"},
            }],
        })
        function = payload["tools"][0]["function"]
        self.assertNotIn("FREEFORM", function["description"])
        self.assertIn("Call this function with a JSON object",
                      function["description"])
        self.assertIn("*** Environment ID:", function["description"])
        self.assertIn("Original patch grammar:\nstart: patch",
                      function["description"])
        self.assertEqual(function["parameters"]["required"], ["input"])
        self.assertFalse(function["parameters"]["additionalProperties"])


class ResponsesGatewayTest(_Harness, unittest.TestCase):
    def test_non_stream_response(self):
        status, body, _ = self.post("/v1/responses", {
            "model": "imodel/fake-model",
            "input": "ping",
            "stream": False,
        })
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["object"], "response")
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["model"], "fake-model")
        self.assertEqual(payload["output"][0]["type"], "message")
        self.assertEqual(payload["output"][0]["content"][0]["type"], "output_text")
        self.assertEqual(payload["output"][0]["content"][0]["text"], "echo:ping")
        self.assertEqual(payload["usage"]["input_tokens"], 3)
        self.assertEqual(payload["usage"]["output_tokens"], 5)
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["body"]["messages"][-1]["content"], "ping")
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "chat.message")

    def test_non_stream_tool_call(self):
        self.upstream.nonstream_response = {
            "id": "chatcmpl-tool",
            "choices": [{
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "call_9", "type": "function",
                                    "function": {"name": "shell",
                                                 "arguments": "{\"cmd\":\"ls\"}"}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": "run"}]}],
            "tools": [{"type": "function", "name": "shell",
                       "parameters": {"type": "object", "properties": {}}}],
            "stream": False,
        })
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["output"][0]["type"], "function_call")
        self.assertEqual(payload["output"][0]["call_id"], "call_9")
        self.assertEqual(payload["output"][0]["name"], "shell")
        self.assertEqual(payload["output"][0]["arguments"], "{\"cmd\":\"ls\"}")
        self.assertFalse(payload["end_turn"])
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["body"]["tools"][0]["type"], "function")
        self.assertEqual(call["body"]["tools"][0]["function"]["name"], "shell")

    def test_stream_text_and_reasoning(self):
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": "hi",
            "stream": True,
        })
        self.assertEqual(status, 200)
        events = self.sse(body)
        names = [name for name, _data in events]
        self.assertIn("response.created", names)
        self.assertIn("response.reasoning_summary_text.delta", names)
        self.assertIn("response.output_text.delta", names)
        self.assertIn("response.output_item.done", names)
        self.assertIn("response.completed", names)
        completed = json.loads([data for name, data in events
                                if name == "response.completed"][-1])
        resp = completed["response"]
        self.assertEqual(resp["status"], "completed")
        types = [item["type"] for item in resp["output"]]
        self.assertEqual(types, ["reasoning", "message"])
        self.assertEqual(resp["output"][1]["content"][0]["text"], "hello")
        self.assertEqual(resp["usage"]["input_tokens"], 2)
        self.assertEqual(resp["usage"]["output_tokens"], 4)

    def test_stream_custom_tool_call(self):
        script = [
            ("delta", {"tool_calls": [{
                "index": 0, "id": "call_patch", "type": "function",
                "function": {"name": "apply_patch", "arguments": ""}}]}),
            ("delta", {"tool_calls": [{
                "index": 0,
                "function": {"arguments": "{\"input\":\"*** Begin Patch\"}"}}]}),
        ]
        self.upstream.scripted_streams = {"s1": script, "s2": script}
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": "patch it",
            "tools": [{"type": "custom", "name": "apply_patch",
                       "description": "patch",
                       "format": {"type": "grammar", "syntax": "lark",
                                  "definition": "start: /.+/"}}],
            "stream": True,
        })
        self.assertEqual(status, 200)
        events = self.sse(body)
        done = [json.loads(data)["item"] for name, data in events
                if name == "response.output_item.done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["type"], "custom_tool_call")
        self.assertEqual(done[0]["call_id"], "call_patch")
        self.assertEqual(done[0]["name"], "apply_patch")
        self.assertEqual(done[0]["input"], "*** Begin Patch")
        completed = json.loads([data for name, data in events
                                if name == "response.completed"][-1])
        self.assertFalse(completed["response"]["end_turn"])

    def test_stream_image_uses_kb_vision_purpose(self):
        data_url = "data:image/png;base64," + _tiny_png_b64()
        status, _body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "what color?"},
                {"type": "input_image", "image_url": data_url},
            ]}],
            "stream": True,
        })
        self.assertEqual(status, 200)
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "kb.vision")
        parts = call["body"]["messages"][-1]["content"]
        self.assertTrue(any(p.get("type") == "image_url" for p in parts))

    def test_history_image_does_not_use_kb_vision_purpose(self):
        data_url = "data:image/png;base64," + _tiny_png_b64()
        status, _body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "what color?"},
                    {"type": "input_image", "image_url": data_url}]},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "red"}]},
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "continue"}]},
            ],
            "stream": True,
        })
        self.assertEqual(status, 200)
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "chat.message")


class ResponsesResponsePortedTest(unittest.TestCase):
    """Scenarios ported from CLIProxyAPI's Responses response translator tests."""

    def test_stream_sequence_numbers_and_completed(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_seq"})
        events = list(tr.start())
        events += tr.feed(_chunk({"content": "hi"}))
        events += tr.feed(_chunk({"content": "!"}, finish="stop"))
        events += tr.finish()
        seqs = [data["sequence_number"] for _name, data in events]
        self.assertEqual(seqs, list(range(1, len(events) + 1)))
        self.assertEqual(events[0][0], "response.created")
        self.assertEqual(events[0][1]["response"]["status"], "in_progress")
        self.assertEqual(events[-1][0], "response.completed")
        completed = events[-1][1]["response"]
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["output"][0]["content"][0]["text"], "hi!")
        delta_events = [data for name, data in events
                        if name == "response.output_text.delta"]
        self.assertTrue(all("logprobs" in data for data in delta_events))
        done_msg = [data["item"] for name, data in events
                    if name == "response.output_item.done"][-1]
        self.assertEqual(done_msg["content"][0]["annotations"], [])
        self.assertEqual(done_msg["content"][0]["logprobs"], [])

    def test_stream_finish_reason_length_emits_incomplete(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_inc"})
        events = list(tr.start())
        events += tr.feed(_chunk({"content": "partial"}, finish="length"))
        events += tr.finish()
        names = [name for name, _data in events]
        self.assertIn("response.incomplete", names)
        self.assertNotIn("response.completed", names)
        inc = events[-1][1]["response"]
        self.assertEqual(inc["status"], "incomplete")
        self.assertEqual(inc["incomplete_details"],
                         {"reason": "max_output_tokens"})
        self.assertEqual(inc["output"][0]["status"], "incomplete")
        done_msg = [data["item"] for name, data in events
                    if name == "response.output_item.done"][-1]
        self.assertEqual(done_msg["status"], "incomplete")

        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_cf"})
        events = list(tr.start())
        events += tr.feed(_chunk({"content": "x"}, finish="content_filter"))
        events += tr.finish()
        self.assertEqual(events[-1][0], "response.incomplete")
        self.assertEqual(events[-1][1]["response"]["incomplete_details"],
                         {"reason": "content_filter"})

    def test_stream_interleaved_text_reasoning_text(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_mix"})
        events = list(tr.start())
        events += tr.feed(_chunk({"content": [
            {"type": "text", "text": "A"},
            {"type": "thinking", "thinking": "T"},
            {"type": "text", "text": "B"},
        ]}, finish="stop"))
        events += tr.finish()
        completed = events[-1][1]["response"]
        output = completed["output"]
        self.assertEqual([item["type"] for item in output],
                         ["message", "reasoning", "message"])
        self.assertEqual(output[0]["content"][0]["text"], "A")
        self.assertEqual(output[1]["summary"][0]["text"], "T")
        self.assertEqual(output[2]["content"][0]["text"], "B")
        self.assertEqual([item["id"] for item in output],
                         ["msg_resp_mix_0", "rs_resp_mix_0",
                          "msg_resp_mix_0_1"])

    def test_stream_late_tool_identity_and_buffered_args_delta(self):
        meta = {"response_id": "resp_late",
                "tool_map": {"shell": {"name": "shell",
                                       "namespace": None, "custom": False}}}
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        first = tr.feed(_chunk(_tool_delta(
            0, name="shell", arguments='{"cmd":')))
        self.assertFalse(any(name == "response.output_item.added"
                             for name, _data in first))
        self.assertFalse(any(name == "response.function_call_arguments.delta"
                             for name, _data in first))
        second = tr.feed(_chunk(_tool_delta(
            0, id="call_1", arguments='"ls"}')))
        added = [data for name, data in second
                 if name == "response.output_item.added"]
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["item"]["id"], "fc_call_1")
        deltas = [data["delta"] for name, data in second
                  if name == "response.function_call_arguments.delta"]
        self.assertEqual(deltas, ['{"cmd":"ls"}'])
        events += second
        events += tr.feed(_chunk({}, finish="tool_calls"))
        events += tr.finish()
        completed = events[-1][1]["response"]
        item = completed["output"][0]
        self.assertEqual(item["call_id"], "call_1")
        self.assertEqual(item["arguments"], '{"cmd":"ls"}')
        self.assertEqual(item["status"], "completed")

    def test_stream_missing_tool_id_synthesized_at_terminal(self):
        meta = {"response_id": "resp_syn",
                "tool_map": {"shell": {"name": "shell",
                                       "namespace": None, "custom": False}}}
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(
            _tool_delta(0, name="shell", arguments='{"cmd":"ls"}'),
            finish="tool_calls"))
        events += tr.finish()
        completed = events[-1][1]["response"]
        item = completed["output"][0]
        self.assertEqual(item["call_id"], "call_resp_syn_0_0")
        self.assertEqual(item["id"], "fc_call_resp_syn_0_0")
        self.assertEqual(item["status"], "completed")
        self.assertEqual(item["arguments"], '{"cmd":"ls"}')

    def test_stream_unfinished_partial_tool_does_not_complete(self):
        meta = {"response_id": "resp_part",
                "tool_map": {"shell": {"name": "shell",
                                       "namespace": None, "custom": False}}}
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_1", name="shell", arguments='{"cmd":')))
        events += tr.finish()
        names = [name for name, _data in events]
        self.assertNotIn("response.completed", names)
        self.assertIn("response.failed", names)
        self.assertFalse(any(name == "response.output_item.done"
                             for name, _data in events))
        self.assertTrue(tr.failed_terminal)

    def test_stream_apply_patch_input_delta_and_strict_failure(self):
        meta = {"response_id": "resp_patch",
                "tool_index": ToolIndex({"tools": [
                    {"type": "custom", "name": "apply_patch"}]})}
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_p", name="apply_patch",
            arguments='{"input":"*** Begin')))
        events += tr.feed(_chunk(_tool_delta(
            0, arguments=' Patch"}')))
        events += tr.feed(_chunk({}, finish="stop"))
        events += tr.finish()
        deltas = [data["delta"] for name, data in events
                  if name == "response.custom_tool_call_input.delta"]
        self.assertEqual(deltas, ["*** Begin", " Patch"])
        done_input = [data for name, data in events
                      if name == "response.custom_tool_call_input.done"][0]
        self.assertEqual(done_input["input"], "*** Begin Patch")
        self.assertEqual(done_input["call_id"], "call_p")
        self.assertEqual(done_input["item_id"], "ctc_call_p")
        item_done = [data["item"] for name, data in events
                     if name == "response.output_item.done"][-1]
        self.assertEqual(item_done["type"], "custom_tool_call")
        self.assertEqual(item_done["input"], "*** Begin Patch")
        self.assertEqual(item_done["name"], "apply_patch")
        completed = events[-1][1]["response"]
        self.assertEqual(completed["output"][0]["input"], "*** Begin Patch")

        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(
            _tool_delta(0, id="call_bad", name="apply_patch",
                        arguments='{"input":"x","input":"y"}'),
            finish="stop"))
        events += tr.finish()
        failed = [data for name, data in events
                  if name == "response.failed"]
        self.assertEqual(len(failed), 1)
        error = failed[0]["response"]["error"]
        self.assertEqual(error["code"], "invalid_tool_arguments")
        self.assertEqual(
            error["message"],
            "Invalid apply_patch tool arguments received from upstream.")
        self.assertFalse(any(name == "response.completed"
                             for name, _data in events))

        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(
            _tool_delta(0, id="call_bad2", name="apply_patch",
                        arguments='{"input":"unfinished'),
            finish="stop"))
        events += tr.finish()
        self.assertTrue(any(name == "response.failed"
                            for name, _data in events))

    def test_stream_apply_patch_identity_conflict_fails_once(self):
        meta = {"response_id": "resp_conf",
                "tool_index": ToolIndex({"tools": [
                    {"type": "custom", "name": "apply_patch"}]})}
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_1", name="apply_patch", arguments='{"input":"a')))
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_2", arguments='b"}')))
        events += tr.feed(_chunk({"content": "ignored"}))
        events += tr.finish()
        failed = [data for name, data in events
                  if name == "response.failed"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["response"]["error"]["code"],
                         "invalid_tool_arguments")
        self.assertFalse(any(name == "response.completed"
                             for name, _data in events))
        self.assertFalse(any(name == "response.output_text.delta"
                             for name, _data in events))

    def test_stream_namespace_restoration(self):
        _payload, meta = resp_api.responses_to_chat({
            "model": "m",
            "tools": [{
                "type": "namespace", "name": "editor", "tools": [
                    {"type": "custom", "name": "apply_patch"},
                    {"type": "function", "name": "update_file",
                     "parameters": {"type": "object"}},
                ],
            }],
            "input": "hi",
        })
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_u", name="editor__update_file", arguments="{}"),
            finish="tool_calls"))
        events += tr.finish()
        item = events[-1][1]["response"]["output"][0]
        self.assertEqual(item["type"], "function_call")
        self.assertEqual(item["name"], "update_file")
        self.assertEqual(item["namespace"], "editor")
        self.assertEqual(item["id"], "fc_call_u")

        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_p", name="editor__apply_patch",
            arguments='{"input":"x"}'), finish="stop"))
        events += tr.finish()
        item = events[-1][1]["response"]["output"][0]
        self.assertEqual(item["type"], "custom_tool_call")
        self.assertEqual(item["name"], "apply_patch")
        self.assertEqual(item["namespace"], "editor")
        self.assertEqual(item["input"], "x")

    def test_stream_shell_and_tool_search_items(self):
        _payload, meta = resp_api.responses_to_chat({
            "model": "m",
            "tools": [
                {"type": "shell", "environment": {"type": "local"}},
                {"type": "tool_search", "execution": "client"},
            ],
            "input": "hi",
        })
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_s", name="tool_search",
            arguments='{"query":"x"}'), finish="tool_calls"))
        events += tr.finish()
        item = events[-1][1]["response"]["output"][0]
        self.assertEqual(item["type"], "tool_search_call")
        self.assertEqual(item["status"], "completed")
        self.assertEqual(item["execution"], "client")
        self.assertEqual(item["arguments"], {"query": "x"})

        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_sh", name="__cpa_local_shell",
            arguments='{"commands":["ls"]}'), finish="tool_calls"))
        events += tr.finish()
        item = events[-1][1]["response"]["output"][0]
        self.assertEqual(item["type"], "shell_call")
        self.assertEqual(item["status"], "completed")
        self.assertEqual(item["action"], {"commands": ["ls"]})

        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_bad", name="__cpa_local_shell",
            arguments='{"commands":[]}'), finish="tool_calls"))
        events += tr.finish()
        failed = [data for name, data in events
                  if name == "response.failed"]
        self.assertEqual(len(failed), 1)
        self.assertIn("invalid shell action",
                      failed[0]["response"]["error"]["message"])

    def test_stream_custom_non_apply_patch_input_done_unwrapped(self):
        _payload, meta = resp_api.responses_to_chat({
            "model": "m",
            "tools": [{"type": "custom", "name": "sql"}],
            "input": "hi",
        })
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.start())
        events += tr.feed(_chunk(_tool_delta(
            0, id="call_q", name="sql", arguments='{"input":"SELECT 1"}'),
            finish="stop"))
        events += tr.finish()
        self.assertFalse(any(
            name == "response.custom_tool_call_input.delta"
            for name, _data in events))
        done = [data for name, data in events
                if name == "response.custom_tool_call_input.done"][0]
        self.assertEqual(done["input"], "SELECT 1")
        self.assertNotIn("call_id", done)
        item = events[-1][1]["response"]["output"][0]
        self.assertEqual(item["type"], "custom_tool_call")
        self.assertEqual(item["name"], "sql")
        self.assertEqual(item["input"], "SELECT 1")

    def test_stream_delta_content_variants(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_var"})
        events = list(tr.start())
        events += tr.feed(_chunk({"content": [
            {"type": "text", "text": "A"},
            {"type": "refusal", "refusal": "no"},
            {"type": "custom_part", "payload": "raw"},
        ]}))
        events += tr.feed(_chunk(
            {"reasoning_details": [{"text": "why"}]}))
        events += tr.feed(_chunk({"content": "hi"}, finish="stop"))
        events += tr.finish()
        text_deltas = [data["delta"] for name, data in events
                       if name == "response.output_text.delta"]
        self.assertEqual(text_deltas,
                         ["A", "no", '{"type":"custom_part","payload":"raw"}',
                          "hi"])
        reasoning_deltas = [data["delta"] for name, data in events
                            if name == "response.reasoning_summary_text.delta"]
        self.assertEqual(reasoning_deltas, ["why"])
        completed = events[-1][1]["response"]
        output = completed["output"]
        self.assertEqual([item["type"] for item in output],
                         ["message", "reasoning", "message"])
        self.assertEqual(output[0]["content"][0]["text"],
                         'Ano{"type":"custom_part","payload":"raw"}')
        self.assertEqual(output[1]["summary"][0]["text"], "why")
        self.assertEqual(output[2]["content"][0]["text"], "hi")

    def test_stream_multi_choice_distinct_output_indexes(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_multi"})
        events = list(tr.start())
        events += tr.feed({"choices": [
            {"index": 0, "delta": {"content": "a"}},
            {"index": 1, "delta": {"tool_calls": [{
                "index": 0, "id": "call_1",
                "function": {"name": "shell", "arguments": "{}"}}]},
             "finish_reason": "tool_calls"},
        ]})
        events += tr.finish()
        completed = events[-1][1]["response"]
        output = completed["output"]
        self.assertEqual([item["type"] for item in output],
                         ["message", "function_call"])
        self.assertEqual(output[0]["content"][0]["text"], "a")
        self.assertEqual(output[1]["call_id"], "call_1")
        self.assertEqual(output[1]["arguments"], "{}")

    def test_nonstream_incomplete_and_typed_content(self):
        chat = {
            "id": "chatcmpl-x",
            "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "text", "text": "answer"},
                    ],
                },
                "finish_reason": "length",
            }],
            "usage": {
                "prompt_tokens": 5, "completion_tokens": 6,
                "total_tokens": 11,
                "output_tokens_details": {"reasoning_tokens": 4},
            },
        }
        obj = resp_api.chat_to_response(
            chat, "m", {"response_id": "resp_ns"})
        self.assertEqual(obj["status"], "incomplete")
        self.assertEqual(obj["incomplete_details"],
                         {"reason": "max_output_tokens"})
        self.assertEqual([item["type"] for item in obj["output"]],
                         ["reasoning", "message"])
        self.assertEqual(obj["output"][0]["summary"][0]["text"], "plan")
        self.assertEqual(obj["output"][1]["status"], "incomplete")
        self.assertEqual(obj["output"][1]["content"][0]["text"], "answer")
        self.assertEqual(
            obj["usage"]["output_tokens_details"]["reasoning_tokens"], 4)

        chat = {
            "id": "chatcmpl-y",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "top",
                    "content": [
                        {"type": "thinking", "thinking": "dup"},
                        {"type": "text", "text": "clean"},
                    ],
                },
                "finish_reason": "stop",
            }],
        }
        obj = resp_api.chat_to_response(
            chat, "m", {"response_id": "resp_prio"})
        self.assertEqual(obj["output"][0]["summary"][0]["text"], "top")
        self.assertEqual(obj["output"][1]["content"][0]["text"], "clean")

    def test_nonstream_reasoning_fallback_shell_and_tool_search(self):
        meta = {
            "response_id": "resp_fb",
            "has_reasoning": True,
            "tool_index": ToolIndex({"tools": [
                {"type": "shell", "environment": {"type": "local"}},
                {"type": "tool_search", "execution": "client"},
            ]}),
        }
        chat = {
            "id": "chatcmpl-z",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": "hi",
                    "tool_calls": [
                        {"id": "call_sh", "type": "function",
                         "function": {"name": "__cpa_local_shell",
                                      "arguments": "{\"commands\":[\"ls\"]}"}},
                        {"id": "call_ts", "type": "function",
                         "function": {"name": "tool_search",
                                      "arguments": "{\"query\":\"x\"}"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }],
        }
        obj = resp_api.chat_to_response(chat, "m", meta)
        self.assertEqual([item["type"] for item in obj["output"]],
                         ["reasoning", "message", "shell_call",
                          "tool_search_call"])
        self.assertEqual(obj["output"][0]["summary"], [])
        self.assertEqual(obj["output"][2]["action"], {"commands": ["ls"]})
        self.assertEqual(obj["output"][3]["arguments"], {"query": "x"})

        chat["choices"][0]["message"]["tool_calls"] = [{
            "id": "call_bad", "type": "function",
            "function": {"name": "__cpa_local_shell",
                         "arguments": "{\"commands\":[]}"}}]
        obj = resp_api.chat_to_response(chat, "m", meta)
        self.assertEqual(obj["status"], "failed")
        self.assertEqual(obj["error"]["code"], "invalid_tool_arguments")
        self.assertIn("invalid shell action", obj["error"]["message"])

    def test_nonstream_apply_patch_invalid_and_namespace_restore(self):
        meta = {
            "response_id": "resp_ap",
            "tool_index": ToolIndex({"tools": [
                {"type": "custom", "name": "apply_patch"}]}),
        }
        chat = {
            "id": "chatcmpl-ap",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{
                        "id": "call_p", "type": "function",
                        "function": {"name": "apply_patch",
                                     "arguments": "{\"input\":\"x\",\"input\":\"y\"}"}}],
                },
                "finish_reason": "tool_calls",
            }],
        }
        obj = resp_api.chat_to_response(chat, "m", meta)
        self.assertEqual(obj["status"], "failed")
        self.assertEqual(obj["error"]["code"], "invalid_tool_arguments")
        self.assertEqual(
            obj["error"]["message"],
            "Invalid apply_patch tool arguments received from upstream.")

        _payload, meta = resp_api.responses_to_chat({
            "model": "m",
            "tools": [{
                "type": "namespace", "name": "editor", "tools": [
                    {"type": "custom", "name": "apply_patch"},
                    {"type": "function", "name": "update_file",
                     "parameters": {"type": "object"}},
                ],
            }],
            "input": "hi",
        })
        chat = {
            "id": "chatcmpl-ns",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "call_u", "type": "function",
                         "function": {"name": "editor__update_file",
                                      "arguments": "{}"}},
                        {"id": "call_p", "type": "function",
                         "function": {"name": "editor__apply_patch",
                                      "arguments": "{\"input\":\"x\"}"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }],
        }
        obj = resp_api.chat_to_response(chat, "m", meta)
        output = obj["output"]
        self.assertEqual([item["type"] for item in output],
                         ["function_call", "custom_tool_call"])
        self.assertEqual(output[0]["name"], "update_file")
        self.assertEqual(output[0]["namespace"], "editor")
        self.assertEqual(output[1]["name"], "apply_patch")
        self.assertEqual(output[1]["namespace"], "editor")
        self.assertEqual(output[1]["input"], "x")

    def test_failed_emits_created_and_failed(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_fail"})
        events = list(tr.failed("boom"))
        self.assertEqual([name for name, _data in events],
                         ["response.created", "response.in_progress",
                          "response.failed"])
        failed = events[-1][1]["response"]
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"]["message"], "boom")
        self.assertEqual(events[-1][1]["sequence_number"], 3)


class ResponsesGatewayPortedTest(_Harness, unittest.TestCase):
    def test_stream_apply_patch_input_delta_events(self):
        script = [
            ("delta", {"tool_calls": [{
                "index": 0, "id": "call_patch", "type": "function",
                "function": {"name": "apply_patch", "arguments": ""}}]}),
            ("delta", {"tool_calls": [{
                "index": 0,
                "function": {"arguments": "{\"input\":\"*** Begin"}}]}),
            ("delta", {"tool_calls": [{
                "index": 0,
                "function": {"arguments": " Patch\"}"}}]}),
        ]
        self.upstream.scripted_streams = {"s1": script, "s2": script}
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": "patch it",
            "tools": [{"type": "custom", "name": "apply_patch"}],
            "stream": True,
        })
        self.assertEqual(status, 200)
        events = self.sse(body)
        deltas = [json.loads(data)["delta"] for name, data in events
                  if name == "response.custom_tool_call_input.delta"]
        self.assertEqual(deltas, ["*** Begin", " Patch"])
        self.assertIn("response.completed",
                      [name for name, _data in events])

    def test_stream_apply_patch_invalid_returns_failed_event(self):
        script = [
            ("delta", {"tool_calls": [{
                "index": 0, "id": "call_bad", "type": "function",
                "function": {"name": "apply_patch",
                             "arguments": "{\"input\":\"x\",\"input\":\"y\"}"}}]}),
        ]
        self.upstream.scripted_streams = {"s1": script, "s2": script}
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": "patch it",
            "tools": [{"type": "custom", "name": "apply_patch"}],
            "stream": True,
        })
        self.assertEqual(status, 200)
        events = self.sse(body)
        names = [name for name, _data in events]
        self.assertIn("response.failed", names)
        self.assertNotIn("response.completed", names)
        failed = json.loads([data for name, data in events
                             if name == "response.failed"][-1])
        self.assertEqual(failed["response"]["error"]["code"],
                         "invalid_tool_arguments")

    def test_unsupported_user_media_returns_400(self):
        status, body, _ = self.post_status("/v1/responses", {
            "model": "fake-model",
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_audio", "data": ""}]}],
            "stream": False,
        })
        self.assertEqual(status, 400)
        self.assertIn("input_audio", body.decode("utf-8"))


class ResponsesAuditRegressionTest(unittest.TestCase):
    """Regression tests for discrepancies found in the CLIProxyAPI audit."""

    def test_session_reasoning_flag_without_input_field(self):
        _payload, meta = resp_api.responses_to_chat(
            {"reasoning": {"effort": "medium"}})
        self.assertTrue(meta["has_reasoning"])
        self.assertTrue(meta["request_has_reasoning"])
        _payload, meta = resp_api.responses_to_chat(
            {"input": "hi", "reasoning": {"effort": "high"}})
        self.assertTrue(meta["has_reasoning"])

    def test_nonstream_reasoning_item_echoes_request_reasoning_field(self):
        for req in ({"reasoning": {"effort": "medium"}},
                    {"reasoning": {"effort": "none"}}):
            _p, meta = resp_api.responses_to_chat(req)
            obj = resp_api.chat_to_response({
                "id": "c1",
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": "hello"},
                    "finish_reason": "stop"}],
            }, "m", meta)
            reasoning = [i for i in obj["output"]
                         if i["type"] == "reasoning"]
            self.assertEqual(len(reasoning), 1)
            self.assertEqual(reasoning[0]["summary"], [])

    def test_mixed_media_content_order_and_raw_video_url(self):
        payload, _ = resp_api.responses_to_chat({
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Compare these clips and this image."},
                {"type": "input_video", "video_url": "https://example.com/first.mp4"},
                {"type": "input_image", "image_url": "https://example.com/frame.png", "detail": "low"},
                {"type": "input_video", "video_url": "data:video/mp4;base64,AAECAwQ=", "processing": "static"},
                {"type": "input_text", "text": "Describe the differences."},
            ]}],
        })
        content = payload["messages"][0]["content"]
        self.assertEqual(content, [
            {"type": "text", "text": "Compare these clips and this image."},
            {"type": "video_url", "video_url": {"url": "https://example.com/first.mp4"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/frame.png", "detail": "low"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAECAwQ=", "processing": "static"}},
            {"type": "text", "text": "Describe the differences."},
        ])
        payload, _ = resp_api.responses_to_chat({
            "input": [{"role": "user", "content": [
                {"type": "input_video", "video_url": 123}]}]})
        self.assertEqual(payload["messages"][0]["content"],
                         [{"type": "video_url", "video_url": {"url": 123}}])

    def test_custom_tool_input_unwrap_falls_back_to_raw_arguments(self):
        from loomy2api.responses_tools import unwrap_custom_tool_input
        self.assertEqual(unwrap_custom_tool_input('{"input":"SELECT 1"}'),
                         "SELECT 1")
        self.assertEqual(unwrap_custom_tool_input("{}"), "{}")
        self.assertEqual(unwrap_custom_tool_input('"abc"'), '"abc"')
        self.assertEqual(unwrap_custom_tool_input("  "), "  ")
        self.assertEqual(unwrap_custom_tool_input('{"input":42}'), "42")

    def test_nonstream_nonstandard_usage_fallback(self):
        obj = resp_api.chat_to_response({
            "id": "c1",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": "hi"},
                "finish_reason": "stop"}],
            "usage": {"points_consumed": 5},
        }, "m", {})
        self.assertEqual(obj["usage"], {"points_consumed": 5})

    def test_parallel_tool_calls_echoed_in_response(self):
        _p, meta = resp_api.responses_to_chat({
            "input": "hi", "parallel_tool_calls": False})
        obj = resp_api.chat_to_response({
            "id": "c1",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": "hi"},
                "finish_reason": "stop"}],
        }, "m", meta)
        self.assertFalse(obj["parallel_tool_calls"])
        tr = resp_api.ResponseStreamTranslator("m", meta)
        events = list(tr.feed(_chunk({"content": "hi"}, finish="stop")))
        events += list(tr.finish())
        completed = [d["response"] for e, d in events
                     if e == "response.completed"][0]
        self.assertFalse(completed["parallel_tool_calls"])

    def test_usage_only_chunks_do_not_open_stream_or_lose_usage(self):
        tr = resp_api.ResponseStreamTranslator(
            "m", {"response_id": "resp_u"})
        early = tr.feed({"choices": [], "usage": {
            "prompt_tokens": 11, "completion_tokens": 0}})
        self.assertEqual(early, [])
        early2 = tr.feed(_chunk({}, usage={"prompt_tokens": 11}))
        self.assertEqual(early2, [])
        events = tr.feed(_chunk({"content": "hi"}, finish="stop"))
        events += tr.finish()
        self.assertEqual(events[0][0], "response.created")
        self.assertEqual(events[-1][1]["response"]["usage"]["input_tokens"], 11)

    def test_apply_patch_decoder_ported_splits_and_errors(self):
        from loomy2api.responses_tools import (
            ApplyPatchInputDecoder, PatchInputError)
        cases = [
            ('{"input":""}', ""),
            (r'{"input":"\"\\\/\b\f\n\r\t\u0000\u0041\u4e2d\u6587"}',
             '"\\/\b\f\n\r\t\x00A中文'),
            (r'{"in\u0070ut":"patch"}', "patch"),
            (r'{"input":"before\uD83D\uDE00after"}', "before😀after"),
            ('{"input":"¢中文😀�"}', "¢中文😀�"),
        ]
        for arguments, want in cases:
            for split in range(len(arguments) + 1):
                d = ApplyPatchInputDecoder()
                out = d.push(arguments[:split]) + d.push(arguments[split:])
                tail, full = d.finish(arguments)
                self.assertEqual(out + tail, want)
                self.assertEqual(full, want)
        invalid = [
            "", "[]", "{}", '{"patch":"x"}', '{"input":42}', '{"input":null}',
            '{"input":"x","input":"y"}', '{"input":"x","extra":"y"}',
            '{"input":"x",}', '{"input":"x"}{}', r'{"input":"\q"}',
            r'{"input":"\uD83D"}', r'{"input":"\uDE00"}',
            r'{"input":"\uD83D\u0041"}', '{"input":"x\ny"}',
        ]
        for arguments in invalid:
            d = ApplyPatchInputDecoder()
            with self.assertRaises(PatchInputError):
                d.push(arguments)
                d.finish(arguments)
        # Error during finish must stay terminal.
        d = ApplyPatchInputDecoder()
        d.push('{"input":"safe')
        with self.assertRaises(PatchInputError):
            d.finish('{"input":"safe\\uD83D"}')
        with self.assertRaises(PatchInputError):
            d.finish('{"input":"safe"}')
        self.assertEqual(d.input(), "safe")

    def test_namespace_long_and_shared_local_rules(self):
        # Shared bare local name is burned for both long declarations.
        shared_local = "s" + "t" * 63
        tools = [
            {"type": "namespace", "name": "mcp__alpha",
             "tools": [{"type": "function", "name": shared_local}]},
            {"type": "namespace", "name": "mcp__beta",
             "tools": [{"type": "function", "name": shared_local}]},
        ]
        payload, _ = resp_api.responses_to_chat({
            "tools": tools,
            "input": [{"type": "function_call", "call_id": "c1",
                       "name": shared_local, "arguments": "{}"}],
        })
        aliases = [t["function"]["name"] for t in payload["tools"]]
        self.assertEqual(len(set(aliases)), 2)
        self.assertNotIn(shared_local, aliases)
        replayed = payload["messages"][0]["tool_calls"][0]["function"]["name"]
        self.assertLessEqual(len(replayed), 64)
        self.assertNotIn(replayed, aliases)

        # Long declaration cannot displace a later flat tool's exact name.
        long_ns = "mcp__a__" + "b" * 60
        qualified = long_ns + "__child_tool"
        flat_name = qualified[-64:]
        tools = [
            {"type": "namespace", "name": long_ns,
             "tools": [{"type": "function", "name": "child_tool"}]},
            {"type": "function", "name": flat_name},
        ]
        payload, _ = resp_api.responses_to_chat({"tools": tools, "input": [
            {"type": "function_call", "call_id": "c1", "name": flat_name,
             "arguments": "{}"},
        ]})
        emitted = [t["function"]["name"] for t in payload["tools"]]
        self.assertEqual(emitted[1], flat_name)
        self.assertNotEqual(emitted[0], flat_name)
        self.assertEqual(payload["messages"][0]["tool_calls"][0]["function"]["name"],
                         flat_name)

    def test_patch_deferred_identity_conflict_cases(self):
        apply_req = {"tools": [{"type": "custom", "name": "apply_patch"}]}
        for rid, rname, invalid in [
            ("c2", "apply_patch", True),
            ("", "apply_patch", True),
            ("c1", "", True),
        ]:
            _p, meta = resp_api.responses_to_chat(apply_req)
            tr = resp_api.ResponseStreamTranslator("m", meta)
            events = tr.feed(_chunk({"tool_calls": [{
                "index": 0, "id": "c1", "function": {"name": "", "arguments": ""}}]}))
            events += tr.feed(_chunk({"tool_calls": [{
                "index": 0, "id": "c2",
                "function": {"name": "", "arguments": '{"input":"x"}'}}]}))
            self.assertNotIn("response.output_item.added", [e for e, _ in events])
            late = tr.feed(_chunk({"tool_calls": [{
                "index": 0, "id": rid, "type": "function",
                "function": {"name": rname, "arguments": ""}}]}, finish="tool_calls"))
            events += late + tr.finish()
            names = [e for e, _ in events]
            self.assertIn("response.failed", names)
            self.assertNotIn("response.completed", names)


class ResponsesAuditGatewayTest(_Harness, unittest.TestCase):
    def test_stream_image_route_substitution_keeps_model(self):
        """A kb.vision turn served by qwen3.8-flash must not drop the
        requested model from the account catalogue."""
        data_url = "data:image/png;base64," + _tiny_png_b64()

        def dynamic(handler, model, body):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            chunk = {"id": "chatcmpl-fake", "model": "qwen3.8-flash",
                     "choices": [{"index": 0, "delta": {"content": "hi"}}]}
            handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            handler.wfile.write(b"data: [DONE]\n\n")
            handler.wfile.flush()

        self.upstream.dynamic_stream = dynamic
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "what?"},
                {"type": "input_image", "image_url": data_url}]}],
            "stream": True,
        })
        self.assertEqual(status, 200)
        self.assertIn("response.completed", [n for n, _ in self.sse(body)])
        for acc in self.gateway.pool.accounts:
            self.assertIn("fake-model", acc.models or ())

    def test_stream_reasoning_details_chunk_reaches_client(self):
        script = [
            ("delta", {"reasoning_details": [{"text": "why"}]}),
            ("delta", {"content": "answer"}),
            ("done", None),
        ]
        self.upstream.scripted_streams = {"s1": script, "s2": script}
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model", "input": "hi", "stream": True})
        self.assertEqual(status, 200)
        events = self.sse(body)
        deltas = [json.loads(d)["delta"] for name, d in events
                  if name == "response.reasoning_summary_text.delta"]
        self.assertEqual(deltas, ["why"])
        self.assertIn("response.completed", [n for n, _ in events])

    def test_stream_invalid_patch_stops_reading_stalled_upstream(self):
        script = [
            ("delta", {"tool_calls": [{
                "index": 0, "id": "call_bad", "type": "function",
                "function": {"name": "apply_patch",
                             "arguments": "{\"input\":\"x\",\"input\":\"y\"}"}}]}),
            ("sleep", 2.5),
            ("done", None),
        ]
        self.upstream.scripted_streams = {"s1": script, "s2": script}
        started = time.time()
        status, body, _ = self.post("/v1/responses", {
            "model": "fake-model",
            "input": "patch",
            "tools": [{"type": "custom", "name": "apply_patch"}],
            "stream": True,
        }, timeout=15)
        elapsed = time.time() - started
        self.assertEqual(status, 200)
        self.assertLess(elapsed, 1.5, f"took too long: {elapsed:.2f}s")
        names = [n for n, _ in self.sse(body)]
        self.assertIn("response.failed", names)
        self.assertNotIn("response.completed", names)


if __name__ == "__main__":
    unittest.main()
