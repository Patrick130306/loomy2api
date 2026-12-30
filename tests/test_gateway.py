"""End-to-end gateway tests against a local fake upstream (hermetic).

Covers: OpenAI chat (stream + non-stream), Anthropic /v1/messages (both),
model catalogue, quota endpoint, passthroughs, API-key auth and account
rotation when one account's session is rejected.
"""

from __future__ import annotations

import base64
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path

from loomy2api.server import Gateway, Handler, Server


def _tiny_png_b64() -> str:
    """A 8×8 solid-red PNG, base64 — enough for the vision-purpose tests."""
    w = h = 8
    raw = b"".join(b"\x00" + bytes((220, 20, 20)) * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()
from loomy2api.upstream import business_error_status
from loomy2api.server import _account_attempts
from tests.support import FakeUpstream, free_port, make_config, write_accounts


class _Harness:
    """Shared fixture: fake upstream + a real gateway on an ephemeral port.

    Deliberately not a ``TestCase`` — the auth tests below need the same
    fixture without inheriting the unauthenticated test cases.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.upstream = FakeUpstream()
        base = self.upstream.start()
        write_accounts(self.dir / "accounts.json", [
            {"name": "a", "session": "s1",
             "identity": {"devid": "web-aaaaaaaaaaaaaaaa",
                          "ua": "Loomy|Desktop|Electron|Windows",
                          "modelid": "Web", "version": "1.0.0",
                          "campus_device_id": "loomy-campus-fixed"},
             "expireAt": int(__import__("time").time()) + 14 * 86400},
            {"name": "b", "session": "s2",
             "identity": {"devid": "web-bbbbbbbbbbbbbbbb",
                          "ua": "Loomy|Desktop|Electron|Windows",
                          "modelid": "Web", "version": "1.0.0",
                          "campus_device_id": "loomy-campus-fixed-b"},
             "expireAt": int(__import__("time").time()) + 14 * 86400},
        ])
        self.cfg = make_config(self.dir, base)
        self.gateway = Gateway(self.cfg)
        self.gateway.pool.bootstrap()
        self.gateway.refresh_models()
        handler = type("Bound", (Handler,), {"gateway": self.gateway})
        self.httpd = Server(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.upstream.stop()
        self.tmp.cleanup()

    # -- helpers --------------------------------------------------------

    def post(self, path, payload, *, stream=False, headers=None, timeout=30):
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST")
        response = urllib.request.urlopen(request, timeout=timeout)
        body = response.read()
        return response.status, body, response

    def post_status(self, path, payload, *, timeout=30):
        """Like :meth:`post` but tolerates an error status instead of raising."""
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST")
        try:
            response = urllib.request.urlopen(request, timeout=timeout)
            return response.status, response.read(), response
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc

    def get(self, path, headers=None):
        request = urllib.request.Request(self.base + path, headers=headers or {})
        response = urllib.request.urlopen(request, timeout=30)
        return response.status, json.loads(response.read())

    def sse(self, body: bytes):
        """Parse an SSE payload into ``[(event, data)]``."""
        events = []
        for block in body.decode("utf-8").split("\n\n"):
            event, data = None, None
            for line in block.splitlines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = line[6:]
            if event or data:
                events.append((event, data))
        return events

    # -- tests ----------------------------------------------------------


class GatewayTestCase(_Harness, unittest.TestCase):
    """OpenAI/Anthropic surface, no gateway-side auth configured."""

    def test_health(self):
        status, payload = self.get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["accounts"], 2)
        self.assertEqual(payload["usable_accounts"], 2)
        self.assertFalse(payload["auth_required"])

    def test_models_lists_the_upstream_catalogue(self):
        _status, payload = self.get("/v1/models")
        ids = [m["id"] for m in payload["data"]]
        self.assertIn("fake-model", ids)
        self.assertTrue(all(m.get("owned_by") != "alias" for m in payload["data"]))

    def test_chat_non_stream(self):
        status, body, _ = self.post("/v1/chat/completions", {
            "model": "imodel/fake-model",
            "messages": [{"role": "user", "content": "ping"}],
        })
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["model"], "fake-model")     # prefix stripped
        self.assertEqual(payload["choices"][0]["message"]["content"], "echo:ping")
        self.assertEqual(payload["usage"]["points_consumed"], 1)

    def test_model_name_is_passed_through_verbatim(self):
        """No alias table: an unknown name goes upstream as-is (so a typo is a
        400 from the upstream, not a silent redirect to another model)."""
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(json.loads(body)["model"], "gpt-4o-mini")

    def test_chat_routes_to_an_account_entitled_to_the_model(self):
        """A limited account must not be picked for a model it cannot serve.

        The upstream answers HTTP 200 with a substituted model instead of an
        error, so the *only* way to keep output correct is to route around it.
        """
        limited, full = self.gateway.pool.get("a"), self.gateway.pool.get("b")
        limited.models = ("fake-model",)
        full.models = ("fake-model", "GLM-5.3-Flash")
        limited.available, full.available = 900, 10   # balance would pick `a`
        status, body, _ = self.post("/v1/chat/completions", {
            "model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 200)
        # The fake upstream echoes whatever id it was given.
        self.assertEqual(json.loads(body)["model"], "GLM-5.3-Flash")
        chat = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")]
        self.assertEqual(chat[-1]["token"], "s2")    # went to `full`, not `a`

    def test_no_entitled_account_answers_400_with_the_reason(self):
        """When every account lost the entitlement the caller must be told.

        Regression: the pool raised ``PoolError`` before any upstream call, the
        chat loop swallowed it and answered a bare 502 with an empty message —
        so the real reason ("no account has GLM-5.3-Flash") never surfaced.
        """
        self.gateway.pool._seen_models.update({"GLM-5.3-Flash", "fake-model"})
        for acc in self.gateway.pool.accounts:
            acc.models = ("fake-model",)
        self.upstream.calls.clear()
        status, body, _ = self.post_status("/v1/chat/completions", {
            "model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": "x"}]})
        payload = json.loads(body)
        self.assertEqual(status, 400)
        self.assertIn("GLM-5.3-Flash", json.dumps(payload, ensure_ascii=False))
        self.assertEqual(payload["error"]["type"], "account_pool_error")
        self.assertFalse([c for c in self.upstream.calls
                          if c["path"].endswith("/chat/completions")])

    def test_stream_no_entitled_account_answers_400(self):
        """The SSE path must fail the same way, not fall back to a 502."""
        self.gateway.pool._seen_models.update({"GLM-5.3-Flash", "fake-model"})
        for acc in self.gateway.pool.accounts:
            acc.models = ("fake-model",)
        status, body, _ = self.post_status("/v1/chat/completions", {
            "model": "GLM-5.3-Flash", "stream": True,
            "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 400)
        self.assertIn("GLM-5.3-Flash", body.decode("utf-8"))

    def test_messages_no_entitled_account_answers_400(self):
        self.gateway.pool._seen_models.update({"GLM-5.3-Flash", "fake-model"})
        for acc in self.gateway.pool.accounts:
            acc.models = ("fake-model",)
        status, body, _ = self.post_status("/v1/messages", {
            "model": "GLM-5.3-Flash", "max_tokens": 8,
            "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 400)
        self.assertIn("GLM-5.3-Flash", body.decode("utf-8"))

    def test_probe_keeps_the_session_on_a_200_login_expired(self):
        """End-to-end: the upstream's real dead-session shape for /models.

        It answers HTTP 200 with ``code 100002`` and no ``data``.  Reading that
        as a successful empty catalogue wiped the session and took the account
        out of routing forever; the probe must instead record a failure, keep
        both the catalogue and the session, and bench the account briefly.
        """
        acc = self.gateway.pool.get("a")
        acc.models = ("fake-model",)
        acc.session, acc.expire_at = "s1", int(__import__("time").time()) + 9 * 86400
        self.upstream.models_session_invalid = ["s1"]

        result = self.gateway.pool.probe_models()
        self.assertEqual(len(result["failed"]), 1)
        self.assertEqual(acc.models, ("fake-model",))   # catalogue kept
        self.assertEqual(acc.session, "s1")             # session kept
        self.assertTrue(acc.in_cooldown)                # benched, not destroyed
        self.assertFalse(acc.login_blocked_until > 0)   # no login attempted

    def test_substituted_model_is_reported_and_dropped(self):
        """If the upstream answers with another id, stop routing that model
        to the account — the response itself is the only signal we get."""
        acc = self.gateway.pool.get("a")
        acc.models = ("fake-model", "GLM-5.3-Flash")
        self.gateway.note_model_substitution(acc, "GLM-5.3-Flash", "fake-model")
        self.assertEqual(acc.models, ("fake-model",))

    def test_image_route_substitution_keeps_the_model(self):
        """A ``kb.vision`` turn is answered by qwen3.8-flash by design; that
        mismatch is routing, not a lost entitlement, and must not drop the
        requested model from the account catalogue."""
        acc = self.gateway.pool.get("a")
        acc.models = ("fake-model", "GLM-5.3-Flash")
        self.gateway.note_model_substitution(
            acc, "GLM-5.3-Flash", "qwen3.8-flash", image_route=True)
        self.assertEqual(acc.models, ("fake-model", "GLM-5.3-Flash"))

    def test_missing_model_falls_back_to_default(self):
        _s, body, _ = self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(json.loads(body)["model"], self.cfg["default_model"])

    def test_chat_stream(self):
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        text = body.decode("utf-8")
        self.assertIn("data: ", text)
        self.assertIn('"content": "hello"', text)
        self.assertIn('"points_consumed": 1', text)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_messages_non_stream(self):
        _s, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]})
        payload = json.loads(body)
        self.assertEqual(payload["type"], "message")
        self.assertEqual(payload["content"][0]["type"], "text")
        self.assertEqual(payload["content"][0]["text"], "echo:hi")
        self.assertEqual(payload["usage"]["output_tokens"], 5)

    def test_messages_stream(self):
        _s, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "stream": True, "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]})
        events = self.sse(body)
        names = [e for e, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-1], "message_stop")
        self.assertIn("content_block_delta", names)
        deltas = [json.loads(d) for e, d in events if e == "content_block_delta"]
        self.assertTrue(any(d["delta"].get("type") == "thinking_delta"
                            and d["delta"].get("thinking") == "think " for d in deltas))
        self.assertTrue(any(d["delta"].get("type") == "text_delta"
                            and d["delta"].get("text") == "hello" for d in deltas))

    def test_messages_stream_early_flush_reports_errors_inside_sse(self):
        """A large prompt flushes 200 + ``: ping`` before the upstream answers;
        an upstream failure must then arrive as SSE error events, not JSON."""
        self.cfg["stream_early_flush_min_tokens"] = 1
        self.cfg["upstream_fault_retries"] = 0
        self.upstream.reject_with = {"fake-model": (504, "upstream hiccup")}
        status, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "stream": True, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(b": ping\n\n"))
        self.assertIn(b"event: message_start", body)
        self.assertIn(b"event: error", body)
        self.assertIn(b"event: message_stop", body)

    def test_chat_call_carries_official_attribution_headers(self):
        """The official client sends ChatId/MsgId/TurnId/InvokeOrigin/purpose
        on every chat call; the upstream's adjudication layer reads them.  The
        gateway must look like the official client on the wire."""
        self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        h = call["headers"]
        self.assertRegex(h["traceparent"],
                         r"^00-[0-9a-f]{32}-[0-9a-f]{16}-01$")
        self.assertEqual(h["loomy-version"], "2.0.2")
        self.assertRegex(h["ChatId"],
                         r"^chat-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
                         r"[0-9a-f]{4}-[0-9a-f]{12}$")
        self.assertRegex(h["MsgId"], r"^msg-")
        self.assertEqual(h["TurnId"], h["MsgId"])
        self.assertEqual(h["InvokeOrigin"], "user")
        self.assertEqual(h["X-Loomy-Request-Purpose"], "chat.message")
        self.assertIn(h["X-Loomy-Device-ID"],
                      {"web-aaaaaaaaaaaaaaaa", "web-bbbbbbbbbbbbbbbb"})

    def test_rate_limit_tries_more_accounts_than_normal_retries(self):
        """A 429 burst can hit more than max_retries+1 accounts; routing must
        keep trying other healthy accounts instead of giving up after five."""
        for i, session in enumerate(("s3", "s4", "s5", "s6"), start=3):
            self.gateway.pool.add_account(f"acc{i}", session=session)
        self.upstream.rate_limit_sessions = ["s1", "s2", "s3", "s4", "s5"]
        status, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["type"], "message")
        calls = [c for c in self.upstream.calls
                 if c["path"].endswith("/chat/completions")]
        self.assertGreaterEqual(len(calls), 6)
        self.assertEqual(calls[-1]["token"], "s6")

    def test_rate_limit_stream_tries_more_accounts(self):
        for i, session in enumerate(("s3", "s4", "s5", "s6"), start=3):
            self.gateway.pool.add_account(f"acc{i}", session=session)
        self.upstream.rate_limit_sessions = ["s1", "s2", "s3", "s4", "s5"]
        status, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 8, "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        events = [e for e, _ in self.sse(body)]
        self.assertIn("message_start", events)
        self.assertIn("message_stop", events)

    def test_account_attempts_zero_disables_extra_rate_limit_budget(self):
        self.assertEqual(_account_attempts({"max_retries": 4,
                                            "rate_limit_retries": 0}), 5)
        self.assertEqual(_account_attempts({"max_retries": 4,
                                            "rate_limit_retries": 16}), 16)

    def test_all_accounts_rate_limited_returns_429(self):
        """When every eligible account is in a rate-limit cooldown the pool
        must answer 429 (retryable), not a hard 400."""
        for name in ("a", "b"):
            acc = self.gateway.pool.get(name)
            acc.cooldown(60, "busy")
            acc.cooldown_reason = "rate_limit"
        status, body, _ = self.post_status("/v1/messages", {
            "model": "fake-model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 429)
        payload = json.loads(body)
        self.assertEqual(payload["error"]["type"], "rate_limit_error")

    def test_one_request_exhausting_all_429_accounts_returns_429(self):
        self.upstream.rate_limit_sessions = ["s1", "s2"]
        status, body, _ = self.post_status("/v1/messages", {
            "model": "fake-model", "max_tokens": 8, "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 429)
        payload = json.loads(body)
        self.assertEqual(payload["error"]["type"], "rate_limit_error")

    def _last_chat_token(self) -> str:
        calls = [c for c in self.upstream.calls
                 if c["path"].endswith("/chat/completions")]
        return calls[-1]["token"] if calls else ""

    def test_session_sticky_reuses_same_account_across_turns(self):
        """A stable metadata user id keeps a conversation on one account even
        when the first user message changes every turn."""
        self.upstream.calls.clear()
        tokens = []
        for turn in range(3):
            self.post("/v1/messages", {
                "model": "fake-model", "max_tokens": 32,
                "metadata": {"user_id": "sess-sticky"},
                "messages": [{"role": "user", "content": f"turn-{turn}"}]})
            tokens.append(self._last_chat_token())
        self.assertEqual(len(set(tokens)), 1)

    def test_session_affinity_header_sticks_across_different_messages(self):
        self.upstream.calls.clear()
        tokens = []
        for turn in range(2):
            self.post("/v1/messages", {
                "model": "fake-model", "max_tokens": 32,
                "messages": [{"role": "user", "content": f"x{turn}"}]},
                headers={"x-session-affinity": "ses_client_one"})
            tokens.append(self._last_chat_token())
        self.assertEqual(len(set(tokens)), 1)

    def test_chat_id_seed_is_read_before_being_popped(self):
        """``chat_id`` is popped into a ChatId header; the sticky seed must be
        extracted from the body before that pop."""
        self.upstream.calls.clear()
        tokens = []
        for turn in range(2):
            self.post("/v1/chat/completions", {
                "model": "fake-model", "chat_id": "conv-42",
                "messages": [{"role": "user", "content": f"q{turn}"}]})
            tokens.append(self._last_chat_token())
        self.assertEqual(len(set(tokens)), 1)

    def test_session_sticky_rebinds_after_rate_limit(self):
        """A 429 drops the bound account; the next turn sticks to the healthy
        replacement instead of walking back into the 429 account."""
        self.upstream.calls.clear()
        self.upstream.rate_limit_sessions = ["s1"]
        payload = {
            "model": "fake-model", "max_tokens": 32,
            "metadata": {"user_id": "sess-429"},
            "messages": [{"role": "user", "content": "hi"}],
        }
        _s, body, _ = self.post("/v1/messages", payload)
        self.assertEqual(json.loads(body)["type"], "message")
        calls = [c for c in self.upstream.calls
                 if c["path"].endswith("/chat/completions")]
        self.assertEqual(calls[0]["token"], "s1")
        self.assertEqual(calls[-1]["token"], "s2")
        before = len(self.upstream.calls)
        self.post("/v1/messages", payload)
        new_calls = [c for c in self.upstream.calls[before:]
                     if c["path"].endswith("/chat/completions")]
        self.assertEqual([c["token"] for c in new_calls], ["s2"])

    def test_chat_id_is_stable_per_account(self):
        """ChatId is derived from the account session, so the turns an account
        serves stay under one attribution id instead of a new conversation per
        request (the official client keeps one per conversation)."""
        for _ in range(2):
            self.post("/v1/messages", {
                "model": "fake-model", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}]})
        by_token: dict = {}
        for c in self.upstream.calls:
            if c["path"].endswith("/chat/completions"):
                by_token.setdefault(c["token"], set()).add(c["headers"]["ChatId"])
        self.assertTrue(by_token)
        for chat_ids in by_token.values():
            self.assertEqual(len(chat_ids), 1)

    def test_vision_request_declares_kb_vision_purpose(self):
        """An inline image must be routed as ``kb.vision``: sent as
        ``chat.message`` the upstream stalls for ~150 s and answers blind
        (measured 2026-11-25); ``kb.vision`` serves it in ~2 s."""
        self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 16,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64",
                                             "media_type": "image/png",
                                             "data": _tiny_png_b64()}},
                {"type": "text", "text": "what color?"}]}]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "kb.vision")
        parts = call["body"]["messages"][-1]["content"]
        self.assertTrue(any(p.get("type") == "image_url" for p in parts))

    def test_history_image_does_not_force_kb_vision(self):
        """Only the current turn decides ``kb.vision``: an earlier image kept
        in a long agent thread must not route later text-only turns through
        the upstream's vision pipeline (served by qwen3.8-flash)."""
        self.post("/v1/chat/completions", {
            "model": "fake-model",
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64,"
                                          + _tiny_png_b64()}},
                    {"type": "text", "text": "what color?"}]},
                {"role": "assistant", "content": "red"},
                {"role": "user", "content": "continue"},
            ]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "chat.message")

    def test_current_turn_image_after_history_uses_kb_vision(self):
        self.post("/v1/chat/completions", {
            "model": "fake-model",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64,"
                                          + _tiny_png_b64()}},
                    {"type": "text", "text": "what is this?"}]},
            ]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "kb.vision")

    def test_text_request_uses_chat_message_purpose(self):
        self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["headers"]["X-Loomy-Request-Purpose"], "chat.message")

    def test_chat_calls_include_session_affinity(self):
        self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertRegex(call["headers"]["x-session-affinity"], r"^ses_[0-9a-f]{32}$")

    def test_session_affinity_is_stable_per_conversation(self):
        """Same account + same first user turn → same affinity across turns;
        a different conversation or account → different affinity."""
        from loomy2api.upstream import _session_affinity
        first = {"messages": [{"role": "user", "content": "hello"}]}
        later = {"messages": [{"role": "user", "content": "hello"},
                              {"role": "assistant", "content": "hi"},
                              {"role": "user", "content": "more"}]}
        self.assertEqual(_session_affinity("s1", first), _session_affinity("s1", later))
        self.assertNotEqual(
            _session_affinity("s1", first),
            _session_affinity("s1", {"messages": [{"role": "user", "content": "other"}]}))
        self.assertNotEqual(_session_affinity("s1", first), _session_affinity("s2", first))

    def test_empty_content_is_filled_for_strict_upstream(self):
        self.post("/v1/chat/completions", {
            "model": "fake-model",
            "messages": [{"role": "user", "content": ""}]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        self.assertEqual(call["body"]["messages"][-1]["content"], " ")

    def test_image_only_message_gets_text_part(self):
        self.post("/v1/chat/completions", {
            "model": "fake-model",
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})
        call = [c for c in self.upstream.calls
                if c["path"].endswith("/chat/completions")][-1]
        parts = call["body"]["messages"][-1]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "[image]"})
        self.assertEqual(parts[1]["type"], "image_url")

    def test_points_endpoint(self):
        _s, payload = self.get("/v1/points")
        self.assertEqual(payload["total_available"], 300)     # 150 × 2 accounts
        self.assertEqual(len(payload["accounts"]), 2)
        self.assertEqual(payload["unique_accounts"], 2)

    def test_points_dedupes_same_user(self):
        """Two sessions of one account must not double-count the quota."""
        self.gateway.pool.get("a").userid = "u1"
        self.gateway.pool.get("b").userid = "u1"
        _s, payload = self.get("/v1/points")
        self.assertEqual(payload["total_available"], 150)
        self.assertEqual(payload["unique_accounts"], 1)

    def test_embeddings_and_images_passthrough(self):
        _s, body, _ = self.post("/v1/embeddings", {"model": "fake-model", "input": ["a"]})
        self.assertEqual(json.loads(body)["data"][0]["embedding"], [0.1])
        _s, body, _ = self.post("/v1/images/generations", {"model": "fake-model",
                                                          "prompt": "cat"})
        img_payload = json.loads(body)
        self.assertIn("url", img_payload["data"][0])
        # the upstream never names the served model; the gateway must surface it
        self.assertEqual(img_payload["requested_model"], "fake-model")
        self.assertEqual(img_payload["served_model"], "hy_image_v3_5_preview")
        emb = [c for c in self.upstream.calls
               if c["path"].endswith("/embeddings")][-1]
        self.assertEqual(emb["headers"]["X-Loomy-Request-Purpose"], "kb.embed")
        img = [c for c in self.upstream.calls
               if c["path"].endswith("/images/generations")][-1]
        self.assertEqual(img["headers"]["X-Loomy-Request-Purpose"], "image.generate")
        # the official client's defaults must be filled in when the caller omits them
        self.assertEqual(img["body"]["size"], "2304x1728")
        self.assertEqual(img["body"]["response_format"], "url")
        self.assertEqual(img["body"]["n"], 1)

    def test_video_models_are_hidden_from_catalogue(self):
        """seedance ids are closed upstream ("该模型暂未开放") — the advertised
        catalogue must leave them out rather than offer an unusable model."""
        self.upstream.models_payload = {
            "object": "list",
            "data": [
                {"id": "seedance-2-5", "object": "model", "type": "chat",
                 "capabilities": {"output_modalities": ["video"]}},
                {"id": "future-video-model", "object": "model", "type": "chat",
                 "capabilities": {"output_modalities": ["video"]}},
                {"id": "fake-model", "object": "model",
                 "capabilities": {"output_modalities": ["text"]}},
            ],
        }
        self.gateway.refresh_models()
        by_id = {m["id"]: m for m in self.gateway.catalogue()}
        self.assertNotIn("seedance-2-5", by_id)
        self.assertNotIn("future-video-model", by_id)
        self.assertIn("fake-model", by_id)

    def test_video_model_prefers_configured_accounts(self):
        """A request for a video id must go to config.video_accounts first."""
        self.cfg["video_accounts"] = ["b"]
        self.post("/v1/chat/completions", {
            "model": "seedance-2-5",
            "messages": [{"role": "user", "content": "a cat"}]})
        calls = [c for c in self.upstream.calls
                 if c["path"].endswith("/chat/completions")]
        self.assertEqual(calls[-1]["token"], "s2")     # b = s2

    def test_image_whitelist_is_tried_first(self):
        """config.image_accounts is tried before the pool: the whitelisted
        account must serve the request even though the other one is fine."""
        self.cfg["image_accounts"] = ["b"]
        status, body, _ = self.post("/v1/images/generations",
                                    {"model": "fake-model", "prompt": "cat"})
        self.assertEqual(status, 200)
        img_calls = [c for c in self.upstream.calls
                     if c["path"].endswith("/images/generations")]
        self.assertEqual([c["token"] for c in img_calls], ["s2"])   # b = s2

    def test_image_whitelist_falls_back_to_pool(self):
        """When every whitelisted account fails, the pool is tried next."""
        self.cfg["image_accounts"] = ["b"]
        self.upstream.image_reject_sessions = {"s2"}
        status, body, _ = self.post("/v1/images/generations",
                                    {"model": "fake-model", "prompt": "cat"})
        self.assertEqual(status, 200)
        img_calls = [c for c in self.upstream.calls
                     if c["path"].endswith("/images/generations")]
        self.assertEqual([c["token"] for c in img_calls], ["s2", "s1"])

    def test_rotation_on_rejected_session(self):
        # make the pick deterministic: the richest account is tried first
        self.gateway.pool.get("a").available = 1000
        self.gateway.pool.get("b").available = 10
        self.upstream.valid_sessions = ["s2"]         # account "a" is now invalid
        status, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "echo:x")
        # the rejected account is cooled down and its dead session dropped
        acc_a = self.gateway.pool.get("a")
        self.assertFalse(acc_a.session_valid)
        self.assertGreater(acc_a.failures, 0)
        self.assertTrue(acc_a.in_cooldown)

    def test_upstream_5xx_does_not_cool_down_the_account(self):
        """A 504/502 from the upstream is not the account's fault: retry on
        another account but keep the first one healthy (it did nothing wrong)."""
        self.upstream.reject_with = {"fake-model": (504, "upstream hiccup")}
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions", {
                "model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(ctx.exception.code, 504)
        self.assertEqual(self.gateway.pool.usable(), self.gateway.pool.accounts)
        for acc in self.gateway.pool.accounts:
            self.assertFalse(acc.in_cooldown,
                             "5xx must not put an account in cooldown")
            self.assertTrue(acc.session_valid, "5xx must not drop the session")

    def test_content_rejection_keeps_accounts_healthy(self):
        """A 403 from the provider's content inspection is *not* an auth error.

        Regression: it used to be classified as an account fault, so a single
        rejected payload wiped every session in the pool (each retry hit the
        next account with the same body and got the same 403) and left the pool
        needing manual SMS re-login.
        """
        self.upstream.content_reject = ["fake-model"]
        self.upstream.calls.clear()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions", {
                "model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(ctx.exception.code, 403)
        # tried once only: rotating cannot help when the payload is the problem
        self.assertEqual([c["path"] for c in self.upstream.calls],
                         ["/api/v1/chat/completions"],
                         "content rejection must not be retried on other accounts")
        self.assertEqual(self.gateway.pool.usable(), self.gateway.pool.accounts)
        for acc in self.gateway.pool.accounts:
            self.assertTrue(acc.session_valid,
                            "content rejection must not drop the session")
            self.assertFalse(acc.in_cooldown,
                             "content rejection must not cool the account down")

    def test_content_rejection_keeps_sessions_in_streaming_path(self):
        """Same guarantee on the streaming path, which is where it bit us."""
        self.upstream.content_reject = ["fake-model"]
        self.upstream.calls.clear()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions", {
                "model": "fake-model", "stream": True,
                "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(ctx.exception.code, 403)
        self.assertEqual([c["path"] for c in self.upstream.calls],
                         ["/api/v1/chat/completions"])
        for acc in self.gateway.pool.accounts:
            self.assertTrue(acc.session_valid)
            self.assertFalse(acc.in_cooldown)

    def test_rotation_when_account_quota_exhausted(self):
        self.upstream.exhausted_sessions = ["s1", "s2"]
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions", {
                "model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(ctx.exception.code, 402)

    def test_http_200_quota_envelope_is_an_account_fault(self):
        body = json.dumps({"error": {"message": "Team quota exhausted",
                                     "type": "insufficient_quota"}}).encode()
        self.assertEqual(business_error_status(body), 402)

    def test_stream_falls_back_to_healthy_account(self):
        self.upstream.valid_sessions = ["s2"]
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("hello", body.decode("utf-8"))

    def test_dead_session_200_json_rotates_to_healthy_account(self):
        """A dead session answers 200 + JSON (code 100002), not 401.

        It must be treated as an account failure and the request retried on a
        healthy account — not parsed as an empty SSE stream.
        """
        self.gateway.pool.get("a").available = 1000      # picked first
        self.gateway.pool.get("b").available = 10
        self.upstream.dead_sessions_200 = ["s1"]
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("hello", body.decode("utf-8"))
        acc_a = self.gateway.pool.get("a")
        self.assertFalse(acc_a.session_valid)
        self.assertTrue(acc_a.in_cooldown)

    def test_dead_session_200_json_rotates_non_stream(self):
        self.gateway.pool.get("a").available = 1000
        self.gateway.pool.get("b").available = 10
        self.upstream.dead_sessions_200 = ["s1"]
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "ping"}]})
        payload = json.loads(body)
        self.assertEqual(payload["choices"][0]["message"]["content"], "echo:ping")
        self.assertFalse(self.gateway.pool.get("a").session_valid)

    def test_reasoning_only_stream_survives_long_thinking(self):
        """A reasoning model that keeps streaming deltas is NOT a stall.

        Before the progress-based watchdog, reasoning-only time was capped at
        `thinking_stall_seconds`; GLM-5.3-Flash routinely thinks for minutes,
        so it was cut off mid-think and surfaced to the client as
        "upstream stream interrupted".  With the watchdog keyed on *any*
        progress, the same stream must complete normally.
        """
        script = []
        for i in range(14):
            script.append(("delta", {"reasoning_content": f"think{i} "}))
            script.append(("sleep", 0.2))          # ~2.8s of pure reasoning
        script.append(("delta", {"content": "done"}))
        # the pool has two accounts and either may be picked, so script both
        self.upstream.scripted_streams["s1"] = script
        self.upstream.scripted_streams["s2"] = script
        self.cfg["stream_progress_stall_seconds"] = 1     # would kill a stall
        self.cfg["stream_stall_seconds"] = 1

        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}, timeout=30)
        text = body.decode("utf-8")
        self.assertIn('"content": "done"', text)
        self.assertNotIn("interrupted", text)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_silent_stream_is_aborted_by_the_watchdog(self):
        """No progress at all must still be caught — and fast."""
        self.upstream.scripted_streams["s1"] = [
            ("delta", {"reasoning_content": "start"}),
            ("sleep", 6),                          # far past the 1s budget
            ("delta", {"content": "too late"}),
        ]
        self.upstream.scripted_streams["s2"] = [
            ("delta", {"reasoning_content": "start"}),
            ("sleep", 6),
            ("delta", {"content": "too late"}),
        ]
        self.cfg["stream_progress_stall_seconds"] = 1
        self.cfg["stream_stall_seconds"] = 1
        self.cfg["stream_retries"] = 0
        started = __import__("time").time()
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}, timeout=30)
        elapsed = __import__("time").time() - started
        self.assertLess(elapsed, 3)                # aborted, not waited out
        self.assertNotIn('"content": "too late"', body.decode("utf-8"))

    def test_upstream_502_burst_is_retried_with_backoff(self):
        """A short 502/504 burst must be absorbed, not handed to the client.

        The upstream's own gateway flakes in bursts that clear on their own, so
        the retry has to *wait* between attempts — rotating accounts alone lands
        every attempt in the same bad window.  One 502 then success must yield a
        normal answer.
        """
        self.cfg["upstream_fault_backoff"] = 0.01     # keep the test fast
        self.upstream.flaky_chat = {"fake-model": (502, 1)}
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn(b"hello", body)                 # recovered, not a 502
        chat_calls = [c for c in self.upstream.calls
                      if c["path"].endswith("/chat/completions")]
        self.assertGreaterEqual(len(chat_calls), 2)   # it did retry

    def test_upstream_502_burst_is_retried_non_stream(self):
        self.cfg["upstream_fault_backoff"] = 0.01
        self.upstream.flaky_chat = {"fake-model": (502, 1)}
        status, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "ping"}]})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"],
                         "echo:ping")

    def test_persistent_upstream_502_is_logged_when_given_up(self):
        """When the client finally gets a 502, the log must say so.

        The per-attempt lines only show retries; the give-up path used to write
        nothing, so a real client-facing 502 could not be diagnosed afterwards.
        """
        self.cfg["upstream_fault_backoff"] = 0.01
        self.upstream.reject_with = {"fake-model": (502, "bad gateway")}
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions", {
                "model": "fake-model", "stream": True,
                "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(ctx.exception.code, 502)
        log = Path(self.gateway.log.path).read_text(encoding="utf-8", errors="replace")
        self.assertIn("放弃", log)
        self.assertIn("返回 502 给客户端", log)

    def test_upstream_5xx_burst_is_capped_and_529_for_anthropic_stream(self):
        """A persistent upstream 5xx must stop burning accounts, and the
        Anthropic surface must answer 529/overloaded_error so Claude Code
        retries instead of reporting a server error.

        Observed in production: five accounts × a 4-7 s round-trip meant ~30 s
        of client silence before a bare 502, and the client often dropped the
        connection first.  Only ``upstream_fault_retries + 1`` accounts may be
        contacted on upstream 5xx.
        """
        self.cfg["upstream_fault_backoff"] = 0.01
        self.cfg["upstream_fault_retries"] = 0
        self.upstream.reject_with = {"fake-model": (503, "busy")}
        status, body, _ = self.post_status("/v1/messages", {
            "model": "fake-model", "stream": True, "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 529)
        self.assertEqual(json.loads(body)["error"]["type"], "overloaded_error")
        chat_calls = [c for c in self.upstream.calls
                      if c["path"].endswith("/chat/completions")]
        self.assertEqual(len(chat_calls), 1)      # capped, did not rotate on
        log = Path(self.gateway.log.path).read_text(encoding="utf-8", errors="replace")
        self.assertIn("上游异常已达上限", log)
        self.assertIn("返回 529 给客户端", log)

    def test_upstream_5xx_becomes_529_for_anthropic_non_stream(self):
        self.cfg["upstream_fault_backoff"] = 0.01
        self.cfg["upstream_fault_retries"] = 1
        self.upstream.reject_with = {"fake-model": (504, "timeout")}
        status, body, _ = self.post_status("/v1/messages", {
            "model": "fake-model", "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 529)
        self.assertEqual(json.loads(body)["error"]["type"], "overloaded_error")

    def test_empty_stream_retry_switches_account(self):
        """An empty stream must not be retried on the same account."""
        self.gateway.pool.get("a").available = 1000
        self.gateway.pool.get("b").available = 10
        self.upstream.empty_stream_sessions = ["s1"]
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("hello", body.decode("utf-8"))
        # both accounts were contacted, i.e. the retry moved on
        tokens = [c["token"] for c in self.upstream.calls
                  if c["path"].endswith("/chat/completions")]
        self.assertIn("s2", tokens)

    def test_empty_stream_is_not_recorded_as_success(self):
        self.upstream.empty_stream_sessions = ["s1", "s2"]
        _s, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
        for acc in self.gateway.pool.accounts:
            self.assertGreater(acc.failures, 0)
        # the client still gets a terminal event, not a silent truncation
        # (an empty stream is not an account fault, so no cooldown)
        self.assertIn(b"[DONE]", body)
        self.assertIn(b'"finish_reason": "error"', body)
        for acc in self.gateway.pool.accounts:
            self.assertFalse(acc.in_cooldown)

    def test_messages_retry_does_not_repeat_message_start(self):
        """One response must carry exactly one message_start.

        The translator used to be started before the upstream said anything,
        so each failed attempt emitted a complete empty message and the retry
        opened a second one inside the same response.
        """
        self.upstream.empty_stream_sessions = ["s1"]
        self.gateway.pool.get("a").available = 1000
        self.gateway.pool.get("b").available = 10
        _s, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "stream": True, "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]})
        names = [e for e, _ in self.sse(body)]
        self.assertEqual(names.count("message_start"), 1)
        self.assertEqual(names.count("message_stop"), 1)
        self.assertIn("content_block_delta", names)

    def test_messages_all_empty_streams_close_with_one_error(self):
        """No attempt produced output: one message_start, an error, one stop."""
        self.upstream.empty_stream_sessions = ["s1", "s2"]
        _s, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "stream": True, "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]})
        events = self.sse(body)
        names = [e for e, _ in events]
        self.assertEqual(names.count("message_start"), 1)
        self.assertEqual(names.count("message_stop"), 1)
        self.assertIn("error", names)

    def test_bad_json_returns_400(self):
        request = urllib.request.Request(self.base + "/v1/chat/completions",
                                         data=b"{not json",
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("JSON", ctx.exception.read().decode("utf-8"))

    def test_unknown_path_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/nope", {})
        self.assertEqual(ctx.exception.code, 404)

    def test_admin_accounts(self):
        _s, payload = self.get("/v1/admin/accounts")
        self.assertEqual(payload["count"], 2)
        self.assertNotIn('"password":', json.dumps(payload))


class ProxyEgressTestCase(unittest.TestCase):
    """Per-account egress proxy plumbing (no network involved)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cfg = make_config(self.dir, "http://127.0.0.1:1")

    def tearDown(self):
        self.tmp.cleanup()

    def test_proxy_auth_header_from_credentials(self):
        from loomy2api.httpc import proxy_auth_headers
        headers = proxy_auth_headers("http://alice:s3cret@10.0.0.1:3128")
        token = headers["Proxy-Authorization"].split(" ", 1)[1]
        self.assertEqual(base64.b64decode(token).decode(), "alice:s3cret")
        self.assertEqual(proxy_auth_headers("http://10.0.0.1:3128"), {})

    def test_account_proxy_round_trips_through_accounts_file(self):
        from loomy2api.account import Account
        acc = Account.from_dict({"name": "a", "proxy": "http://u:p@1.2.3.4:8080"})
        self.assertEqual(acc.proxy, "http://u:p@1.2.3.4:8080")
        self.assertEqual(acc.to_dict()["proxy"], "http://u:p@1.2.3.4:8080")
        # credentials are masked in the status view
        self.assertEqual(acc.public_dict()["proxy"], "http://u:***@1.2.3.4:8080")

    def test_model_call_uses_per_account_proxy(self):
        from loomy2api import upstream as up
        captured = {}
        original = up.http_request

        def fake(url, **kwargs):
            captured.update(kwargs)
            return 200, {}, b'{"data": []}'

        up.http_request = fake
        try:
            gw = up.ModelGateway(self.cfg)
            gw.call("sess", "chat/completions",
                    {"model": "m", "messages": []},
                    proxy="http://u:p@127.0.0.1:3128", method="POST")
            self.assertEqual(captured["proxy"], "http://u:p@127.0.0.1:3128")
            # no per-account proxy → global config (empty here = direct)
            gw.call("sess", "chat/completions", {"model": "m", "messages": []},
                    method="POST")
            self.assertEqual(captured["proxy"], "")
        finally:
            up.http_request = original

    def test_global_proxy_is_the_fallback(self):
        from loomy2api import upstream as up
        self.cfg["proxy"] = "http://global:8080"
        captured = {}
        original = up.http_request

        def fake(url, **kwargs):
            captured.update(kwargs)
            return 200, {}, b'{"data": []}'

        up.http_request = fake
        try:
            gw = up.ModelGateway(self.cfg)
            gw.call("sess", "chat/completions", {"model": "m", "messages": []},
                    method="POST")
            self.assertEqual(captured["proxy"], "http://global:8080")
        finally:
            up.http_request = original


class ServeCallbackTestCase(unittest.TestCase):
    """``serve(on_server=...)`` hands the bound server to the embedder.

    The Android app uses it to close the old listener before rebinding on
    another interface (loopback <-> LAN); without the callback it cannot tell
    when the socket is actually bound.
    """

    def test_on_server_receives_bound_server(self):
        from loomy2api.server import serve

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        upstream = FakeUpstream()
        base = upstream.start()
        self.addCleanup(upstream.stop)
        cfg = make_config(Path(tmp.name), base)
        cfg["port"] = 0
        seen = {}

        def on_server(httpd):
            seen["server"] = httpd
            # serve_forever() starts right after the callback returns, so stop
            # the loop from a separate thread instead of blocking here.
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        serve(cfg, on_server=on_server)
        self.assertIsNotNone(seen.get("server"))
        self.assertGreater(seen["server"].server_address[1], 0)


class InstanceLockTestCase(unittest.TestCase):
    """Only one gateway may serve an account pool.

    Measured on Windows: ``bind(("0.0.0.0", P))`` and ``bind(("127.0.0.1", P))``
    both succeed, so a second ``serve`` used to come up alongside the first and
    the two pools invalidated each other's sessions mid-request.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "gateway.lock"

    def _locked_by_another_process(self, script: str) -> "subprocess.Popen":
        """Start a child that holds the lock until its stdin closes."""
        child = subprocess.Popen(
            [sys.executable, "-c", script, str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            cwd=str(Path(__file__).resolve().parent.parent))
        self.addCleanup(lambda: (child.stdin.close(), child.stdout.close(),
                                 child.wait(timeout=10)))
        self.assertEqual(child.stdout.readline().strip(), "locked")
        return child

    def test_second_lock_is_refused_and_reports_the_holder(self):
        from loomy2api.server import AlreadyRunning, InstanceLock

        holder = self._locked_by_another_process(
            "import sys\n"
            "from pathlib import Path\n"
            "from loomy2api.server import InstanceLock\n"
            "lk = InstanceLock(Path(sys.argv[1])); lk.acquire()\n"
            "print('locked', flush=True)\n"
            "sys.stdin.read()\n")

        loser = InstanceLock(self.path)
        with self.assertRaises(AlreadyRunning) as ctx:
            loser.acquire()
        # the loser must be able to name the process holding the lock
        self.assertEqual(loser.holder(), str(holder.pid))
        self.assertEqual(ctx.exception.args[0], str(holder.pid))

    def test_lock_is_reusable_after_release(self):
        from loomy2api.server import InstanceLock

        first = InstanceLock(self.path)
        first.acquire()
        first.release()
        second = InstanceLock(self.path)
        second.acquire()
        self.assertEqual(second.holder(), str(os.getpid()))
        second.release()

    def test_same_process_can_reacquire_for_in_place_restart(self):
        """The Android watchdog restarts the gateway in place.

        ``mobile_main.restart_gateway`` closes the listener and calls ``serve``
        again from the same process, possibly before the previous thread has
        released the lock.  A plain cross-process lock would refuse that and
        the app could never come back.
        """
        from loomy2api.server import InstanceLock

        first = InstanceLock(self.path)
        first.acquire()
        second = InstanceLock(self.path)          # same pid -> allowed
        second.acquire()
        second.release()
        # still held by the first, so a third in-process acquire is fine ...
        third = InstanceLock(self.path)
        third.acquire()
        third.release()
        # ... and a different-looking process would still be refused
        first.release()
        fourth = InstanceLock(self.path)
        fourth.acquire()
        fourth.release()

    def test_holder_ignores_whitespace_and_padding(self):
        from loomy2api.server import InstanceLock

        lock = InstanceLock(self.path)
        self.path.write_bytes(b"12345\n\x00\x00\x00")
        self.assertEqual(lock.holder(), "12345")
        self.path.write_bytes(b"not-a-pid\n")
        self.assertEqual(lock.holder(), "")

    def test_serve_refuses_a_busy_port(self):
        """A second gateway must not silently share a port.

        Two processes on the same port is the failure that broke client
        requests: the kernel happily lets ``0.0.0.0:P`` and ``127.0.0.1:P``
        coexist, so the check has to enumerate listeners rather than probe.
        Needs a real child process — an in-process duplicate is allowed on
        purpose (the Android watchdog restarts the gateway in place).
        """
        from loomy2api.server import AlreadyRunning, serve

        port = free_port()
        holder = subprocess.Popen(
            [sys.executable, "-c",
             "import socket,time;"
             "s=socket.socket();"
             "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,0);"
             f"s.bind(('0.0.0.0',{port}));s.listen(5);"
             "print('bound',flush=True);time.sleep(60)"],
            stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (holder.kill(), holder.stdout.close(),
                                 holder.wait(timeout=10)))
        self.assertEqual(holder.stdout.readline().strip(), "bound")

        upstream = FakeUpstream()
        base = upstream.start()
        self.addCleanup(upstream.stop)
        cfg = make_config(Path(self.tmp.name), base)
        cfg["host"], cfg["port"] = "127.0.0.1", port

        with self.assertRaises(AlreadyRunning) as ctx:
            serve(cfg)
        self.assertIn(str(port), str(ctx.exception))
        self.assertIn(str(holder.pid), str(ctx.exception))


class AuthTestCase(_Harness, unittest.TestCase):
    """Same gateway, but with a gateway-side API key configured."""
    def setUp(self):
        super().setUp()
        self.gateway.cfg["api_keys"] = ["secret-key"]

    def test_missing_key_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1/chat/completions",
                      {"model": "fake-model",
                       "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(ctx.exception.code, 401)

    def test_bearer_key_accepted(self):
        status, _body, _ = self.post(
            "/v1/chat/completions",
            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]},
            headers={"Authorization": "Bearer secret-key"})
        self.assertEqual(status, 200)

    def test_x_api_key_accepted(self):
        status, _body, _ = self.post(
            "/v1/chat/completions",
            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]},
            headers={"x-api-key": "secret-key"})
        self.assertEqual(status, 200)

    def test_health_stays_public(self):
        status, _payload = self.get("/health")
        self.assertEqual(status, 200)

    def test_bare_authorization_without_bearer(self):
        """Some clients send the raw key as the Authorization value."""
        status, _body, _ = self.post(
            "/v1/chat/completions",
            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]},
            headers={"Authorization": "secret-key"})
        self.assertEqual(status, 200)

    def test_query_string_key(self):
        status, _body, _ = self.post(
            "/v1/chat/completions?api_key=secret-key",
            {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(status, 200)

    def test_key_with_stray_whitespace_or_quotes(self):
        # (a raw newline can't be sent by urllib and no real client does it,
        #  but trailing spaces and quotes from copy-paste are common)
        for raw in (' "secret-key" ', "bearer secret-key ", " secret-key\t"):
            status, _body, _ = self.post(
                "/v1/chat/completions",
                {"model": "fake-model", "messages": [{"role": "user", "content": "x"}]},
                headers={"Authorization": raw})
            self.assertEqual(status, 200, f"rejected: {raw!r}")

    def test_wrong_key_rejected_and_logged(self):
        buf = io.StringIO()
        original = self.gateway.log
        self.gateway.log = lambda msg, **kw: (buf.write(str(msg) + "\n"), original(msg))[1]
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post("/v1/chat/completions",
                          {"model": "fake-model",
                           "messages": [{"role": "user", "content": "x"}]},
                          headers={"Authorization": "Bearer wrong-key-123456"})
        finally:
            self.gateway.log = original
        self.assertEqual(ctx.exception.code, 401)
        logged = buf.getvalue()
        self.assertIn("[auth] 拒绝", logged)
        self.assertIn("authorization:bearer", logged)
        self.assertIn("wrong-ke…", logged)          # masked, not the full secret
        self.assertNotIn("wrong-key-123456", logged)


class StreamReadTestCase(unittest.TestCase):
    """The upstream SSE reader must not buffer into fixed-size blocks."""

    class _FakeResponse:
        def __init__(self):
            self.calls = []

        def read(self, n=-1):
            self.calls.append(("read", n))
            return b"whole-block"

        def read1(self, n=-1):
            self.calls.append(("read1", n))
            return b"one-token"

    def test_read_chunk_uses_read1(self):
        """``read(n)`` on a BufferedReader blocks until n bytes or EOF, which
        makes token-by-token output arrive as whole sentences.  ``read1``
        returns whatever is available, preserving the upstream cadence."""
        resp = self._FakeResponse()
        chunk = Handler._read_chunk(None, None, resp, 30)
        self.assertEqual(chunk, b"one-token")
        self.assertEqual(resp.calls, [("read1", 4096)])

    def test_read_chunk_falls_back_when_read1_missing(self):
        class _Plain:
            def read(self, n=-1):
                return b"legacy"

        self.assertEqual(Handler._read_chunk(None, None, _Plain(), 30), b"legacy")


if __name__ == "__main__":
    unittest.main()
