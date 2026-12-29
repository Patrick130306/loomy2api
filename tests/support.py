"""Shared test helpers — no third-party dependencies, no network.

Everything runs against a local fake upstream so the suite is hermetic: no
Loomy account, no points and no iFlytek endpoint is ever touched.
"""

from __future__ import annotations

import base64
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------- RSA


def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der(tag: int, content: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(content)) + content


def _int(value: int) -> bytes:
    raw = value.to_bytes((value.bit_length() + 7) // 8 or 1, "big")
    if raw[0] & 0x80:                        # keep the INTEGER positive
        raw = b"\x00" + raw
    return _der(0x02, raw)


def rsa_keypair(bits: int = 512):
    """Toy RSA keypair for round-trip tests (Miller-Rabin, stdlib only)."""
    import random

    def is_prime(n: int, rounds: int = 24) -> bool:
        if n < 2:
            return False
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if n % p == 0:
                return n == p
        d, r = n - 1, 0
        while d % 2 == 0:
            d //= 2
            r += 1
        for _ in range(rounds):
            a = random.randrange(2, n - 1)
            x = pow(a, d, n)
            if x in (1, n - 1):
                continue
            for _ in range(r - 1):
                x = x * x % n
                if x == n - 1:
                    break
            else:
                return False
        return True

    def prime(bits_: int) -> int:
        while True:
            candidate = random.getrandbits(bits_) | (1 << (bits_ - 1)) | 1
            if is_prime(candidate):
                return candidate

    e = 65537
    while True:
        p, q = prime(bits // 2), prime(bits // 2)
        if p == q:
            continue
        phi = (p - 1) * (q - 1)
        if phi % e == 0:
            continue
        d = pow(e, -1, phi)
        return p * q, e, d


def spki_der_b64(n: int, e: int) -> str:
    """Build a SubjectPublicKeyInfo DER for RSA and return it base64-encoded."""
    rsa_oid = bytes.fromhex("06092A864886F70D010101")
    alg = _der(0x30, rsa_oid + b"\x05\x00")
    key = _der(0x30, _int(n) + _int(e))
    spki = _der(0x30, alg + _der(0x03, b"\x00" + key))
    return base64.b64encode(spki).decode()


# ------------------------------------------------------------- fake upstream


class FakeUpstream:
    """Local stand-in for the Loomy model gateway + iFlytek account service.

    Behaviour switches let tests exercise rotation (``valid_sessions``),
    quota exhaustion (``exhausted_sessions``) and error paths.
    """

    def __init__(self):
        self.valid_sessions: Optional[List[str]] = None   # None = accept any
        self.exhausted_sessions: List[str] = []
        #: When true, ``/points/records`` answers HTTP 200 with the real
        #: dead-session body (``code=100002 登录已失效``) instead of a 401.
        #: That is what the upstream actually does, and ignoring it is what
        #: made the panel report "quota unknown" forever.
        self.points_session_invalid = False
        #: Sessions whose ``/models`` answers **HTTP 200 + a business envelope**
        #: (``code=100002 登录已失效``) instead of a catalogue.  The upstream
        #: really does this, and reading it as an empty catalogue silently
        #: removed the account from every routed model.
        self.models_session_invalid: List[str] = []
        #: Sessions the upstream answers with **HTTP 200 + a JSON business
        #: envelope** (``code=100002 登录已失效``) instead of an SSE stream.
        #: That is what the real gateway does for a dead session, and treating
        #: it as a stream is what produced the endless "empty stream" retries.
        self.dead_sessions_200: List[str] = []
        #: Sessions whose stream answers 200 + SSE but sends no data at all.
        self.empty_stream_sessions: List[str] = []
        #: Sessions the image endpoint rejects with 406 (account lacks the
        #: per-account image entitlement the upstream never publishes).
        self.image_reject_sessions: set = set()
        #: Sessions whose chat requests answer HTTP 429 (account-level
        #: ``模型服务当前繁忙`` rate limit).
        self.rate_limit_sessions: List[str] = []
        #: Session token → scripted SSE events, as
        #: ``[("delta", {...}) | ("sleep", seconds) | ("done", None), ...]``.
        #: Lets a test drive a reasoning-only stream that either keeps making
        #: progress (must survive) or goes completely silent (must be killed).
        self.scripted_streams: Dict[str, Any] = {}
        #: model-id substring → (status, message); simulates upstream hiccups
        self.reject_with: Dict[str, Any] = {}
        #: model-id substring → [status, times]: reject the *first* ``times``
        #: matching chat calls with ``status``, then succeed.  Simulates the
        #: upstream's short 502/504 bursts that clear on their own, so a test
        #: can prove the gateway's retry-with-backoff recovers from them.
        self.flaky_chat: Dict[str, Any] = {}
        self._flaky_seen: Dict[str, int] = {}
        #: model-id substrings the provider's content inspection refuses.  The
        #: reply carries the real upstream shape (403 + ``data_inspection_failed``)
        #: because the gateway keys off those fields to tell "the payload was
        #: rejected" apart from "the credentials were rejected".
        self.content_reject: List[str] = []
        #: Optional non-stream Chat Completion payload override (lets tests
        #: exercise tool-call / reasoning response translation).
        self.nonstream_response: Optional[Dict[str, Any]] = None
        #: Optional ``callable(handler, model, body)`` for dynamic streams.
        self.dynamic_stream: Optional[Any] = None
        self.calls: List[Dict[str, Any]] = []
        self.models_payload = {
            "object": "list",
            "data": [{"id": "fake-model", "object": "model", "name": "Fake (x1.0)",
                      "context_length": 1000,
                      "capabilities": {"reasoning": True, "function_calling": True}}],
        }
        self.quota = {"balance": 100, "dailyBalance": 50, "availableBalance": 150}
        #: session token → the invitation codes that account can hand out, as
        #: ``{"inviteCode", "status", "maxUses", "usedCount"}``.
        self.invite_codes: Dict[str, Any] = {}
        #: every ``/points/activation`` call seen, for assertions.
        self.activations: List[Dict[str, Any]] = []
        #: team identity served by ``GET /user/identity`` and mutated by
        #: ``POST /user/current-team`` (empty ``currentTeamId`` = personal).
        self.team_identity: Dict[str, Any] = {
            "isInternal": False,
            "currentTeamId": "",
            "teams": [{"teamId": "tm_1", "name": "team-one",
                       "description": "", "status": "active",
                       "role": "owner", "joinedAt": "2026-12-01T00:00:00Z"}],
        }
        self.team_balance: Dict[str, Any] = {"currentBalance": 0}
        self.team_calls: List[Dict[str, Any]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port = 0

    # -- lifecycle ------------------------------------------------------

    def start(self) -> str:
        handler = self._make_handler()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}/api/v1"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    # -- helpers --------------------------------------------------------

    def _token(self, handler) -> str:
        auth = handler.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return handler.headers.get("token") or ""

    def _reject(self, handler, status: int, message: str = "denied") -> None:
        body = json.dumps({"error": {"message": message}}).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _reject_content(self, handler) -> None:
        """403 as the provider's content inspection emits it (not an auth error)."""
        body = json.dumps({"error": {
            "message": "内容可能包含敏感信息，无法处理，请调整后重试",
            "type": "data_inspection_failed", "param": None, "code": 403,
            "metadata": {"provider_name": "alibaba-dashscope"},
        }}).encode()
        handler.send_response(403)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _send_json(self, handler, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _make_handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def _read(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    return json.loads(raw.decode("utf-8")) if raw else {}
                except Exception:                       # noqa: BLE001
                    return {}

            def do_GET(self):                           # noqa: N802
                token = fake._token(self)
                path = self.path.split("?")[0]
                fake.calls.append({"path": path, "token": token, "body": None,
                                   "headers": dict(self.headers.items())})
                if fake.valid_sessions is not None and token not in fake.valid_sessions:
                    return fake._reject(self, 401, "invalid session")
                if path.endswith("/models"):
                    if token in fake.models_session_invalid:
                        return fake._send_json(self, {
                            "code": "100002", "desc": "登录已失效，请重新登录",
                            "data": {}})
                    return fake._send_json(self, fake.models_payload)
                if path.endswith("/points/records"):
                    if fake.points_session_invalid:
                        return fake._send_json(self, {
                            "code": "100002", "desc": "登录已失效，请重新登录",
                            "data": {}})
                    return fake._send_json(self, {
                        "code": "000000", "desc": "成功",
                        "data": dict(fake.quota, list=[])})
                if path.endswith("/user/identity"):
                    return fake._send_json(self, {
                        "code": "000000", "desc": "成功",
                        "data": fake.team_identity})
                if path.endswith("/team-points/balance"):
                    if not fake.team_identity.get("currentTeamId"):
                        return fake._send_json(self, {
                            "code": "100001", "desc": "当前未切换到团队",
                            "data": {}})
                    return fake._send_json(self, {
                        "code": "000000", "desc": "成功",
                        "data": fake.team_balance})
                return fake._reject(self, 404, "not found")

            def do_POST(self):                          # noqa: N802
                token = fake._token(self)
                path = self.path.split("?")[0]
                body = self._read()
                fake.calls.append({"path": path, "token": token, "body": body,
                                   "headers": dict(self.headers.items())})
                if fake.valid_sessions is not None and token not in fake.valid_sessions:
                    return fake._reject(self, 401, "invalid session")
                if token in fake.exhausted_sessions:
                    return fake._reject(self, 402, "insufficient points")
                if token in fake.dead_sessions_200:
                    # real upstream shape: HTTP 200, JSON body, no SSE
                    return fake._send_json(self, {
                        "code": "100002", "desc": "登录已失效，请重新登录",
                        "data": {}})
                if (token in fake.rate_limit_sessions
                        and path.endswith("/chat/completions")):
                    return fake._reject(self, 429, "模型服务当前繁忙，请稍候")

                if path.endswith("/chat/completions"):
                    model = body.get("model", "fake-model")
                    for needle in fake.content_reject:
                        if needle in str(model):
                            return fake._reject_content(self)
                    for needle, (status, message) in fake.reject_with.items():
                        if needle in str(model):
                            return fake._reject(self, status, message)
                    for needle, (status, times) in fake.flaky_chat.items():
                        if needle in str(model):
                            seen = fake._flaky_seen.get(needle, 0)
                            if seen < times:
                                fake._flaky_seen[needle] = seen + 1
                                return fake._reject(self, status, "upstream flaked")
                    if body.get("stream"):
                        if fake.dynamic_stream is not None:
                            return fake.dynamic_stream(self, model, body)
                        if token in fake.empty_stream_sessions:
                            return self._empty_stream()
                        if token in fake.scripted_streams:
                            return self._scripted_stream(model,
                                                         fake.scripted_streams[token])
                        return self._stream(model)
                    if fake.nonstream_response is not None:
                        payload = dict(fake.nonstream_response)
                        payload.setdefault("model", model)
                        return fake._send_json(self, payload)
                    return fake._send_json(self, {
                        "id": "chatcmpl-fake", "object": "chat.completion",
                        "model": model,
                        "choices": [{"index": 0, "message": {
                            "role": "assistant",
                            "content": f"echo:{body.get('messages', [{}])[-1].get('content')}"},
                            "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 5,
                                  "points_consumed": 1},
                    })
                if path.endswith("/points/first-login"):
                    return fake._send_json(self, {
                        "code": "000000", "desc": "成功",
                        "data": {"dailyQuota": 5000, "dailyConsumed": 0,
                                 "dailyBalance": 5000, "permanentBalance": 0,
                                 "registerReward": 0, "inviteeReward": 0,
                                 "inviterReward": 0,
                                 "invitationCodes": fake.invite_codes.get(token, []),
                                 "alreadyProcessed": True}})
                if path.endswith("/user/current-team"):
                    team_id = str(body.get("teamId") or "")
                    fake.team_calls.append({"token": token, "team_id": team_id})
                    known = {str(t.get("teamId"))
                             for t in fake.team_identity.get("teams") or []}
                    if team_id and team_id not in known:
                        return fake._send_json(self, {
                            "code": "100003", "desc": "团队不存在", "data": {}})
                    fake.team_identity["currentTeamId"] = team_id
                    return fake._send_json(self, {
                        "code": "000000", "desc": "成功",
                        "data": {"currentTeamId": team_id}})
                if path.endswith("/points/activation"):
                    code = str(body.get("inviteCode") or "")
                    fake.activations.append({"token": token, "code": code})
                    known = {c.get("inviteCode") for codes in fake.invite_codes.values()
                             for c in codes}
                    if code not in known:
                        return fake._send_json(self, {
                            "code": "100003", "desc": "邀请码无效", "data": {}})
                    return fake._send_json(self, {
                        "code": "000000", "desc": "成功",
                        "data": {"activated": True, "alreadyActivated": False,
                                 "appliedInvitationCode": code,
                                 "inviteeReward": 5000, "inviterReward": 5000,
                                 "permanentBalance": 5000, "dailyBalance": 5000}})
                if path.endswith("/images/generations"):
                    if token in fake.image_reject_sessions:
                        return fake._reject(self, 406, "当前账号暂不支持图片生成")
                    return fake._send_json(self, {
                        "data": [{"url": "http://x/1441669661-hy_image_v3_5_preview-"
                                          "0123456789abcdef0123456789abcdef_0.png"}],
                        "points_consumed": 110})
                if path.endswith("/embeddings"):
                    return fake._send_json(self, {"data": [{"index": 0, "embedding": [0.1]}]})
                return fake._reject(self, 404, "not found")

            def _empty_stream(self) -> None:
                """SSE headers, then EOF without a single event."""
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()

            def _scripted_stream(self, model: str, script) -> None:
                """Replay a per-event script so a test can shape the cadence.

                Each item is ``("delta", {…})`` to emit a data chunk,
                ``("sleep", seconds)`` to stall, or ``("done", None)`` to end.
                """
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for kind, value in script:
                    if kind == "sleep":
                        time.sleep(float(value))
                        continue
                    if kind == "done":
                        break
                    payload = {"id": "chatcmpl-fake", "model": model,
                               "choices": [{"index": 0, "delta": value}]}
                    try:
                        self.wfile.write(
                            f"data: {json.dumps(payload)}\n\n".encode())
                        self.wfile.flush()
                    except OSError:
                        return
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass

            def _stream(self, model: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant",
                                                        "reasoning_content": "think "}}]},
                    {"choices": [{"index": 0, "delta": {"content": "hello"}}]},
                    {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 4,
                                              "points_consumed": 1}},
                ]
                for chunk in chunks:
                    payload = {"id": "chatcmpl-fake", "model": model, **chunk}
                    self.wfile.write(
                        f"data: {json.dumps(payload)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        return Handler


# ------------------------------------------------------------------ cfg/pool


class FakeAccountClient:
    """Stand-in for :class:`loomy2api.account.AccountClient` (no network).

    Records logins so tests can assert *when* a session was refreshed, and
    mimics identity binding without touching the account service.
    """

    def __init__(self, session_prefix: str = "testsession"):
        self.fills: List[str] = []
        self.rebinds: List[str] = []
        self.session_prefix = session_prefix
        self.counter = 0

    def identity_mode(self) -> str:
        return "per_account"

    def ensure_identity(self, account):
        from loomy2api.account import new_identity
        if not account.identity:
            account.identity = new_identity("per_account")
        return account.identity

    def rebind_identity(self, account):
        from loomy2api.account import new_identity
        account.identity = new_identity("per_account")
        self.rebinds.append(account.name)
        return account.identity

    def fill(self, account):
        import time as _time
        self.counter += 1
        self.fills.append(account.name)
        account.session = f"{self.session_prefix}{self.counter}"
        account.userid = account.userid or f"uid-{account.loginid}"
        account.obtained_at = int(_time.time())
        account.expire_at = account.obtained_at + 14 * 86400
        return account

    # SMS helper used by the CLI paths
    def send_sms_code(self, phone, identity=None, proxy=None):
        return {"code": "000000", "data": {"msgid": "msgid-test"}}

    def login_by_sms(self, phone, code, msgid, identity=None, proxy=None):
        return {"session": "sms-session", "userid": "uid-sms", "phone": phone}

    def login_by_password(self, loginid, password, identity=None, proxy=None):
        return {"session": "pwd-session", "userid": f"uid-{loginid}", "phone": loginid}

    def get_public_key(self, identity=None, proxy=None):
        return "MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQDN", "rcode-test"

    # password upgrade (POST /userinfo/update/pwd)
    def set_password(self, session, new_password, identity=None, proxy=None):
        if not hasattr(self, "passwords"):
            self.passwords = []
        self.passwords.append((session, new_password))

    def password_status(self, session, identity=None, proxy=None):
        return False


def write_accounts(path: Path, accounts: List[Dict[str, Any]]) -> None:
    path.write_text(json.dumps({"accounts": accounts}, ensure_ascii=False),
                    encoding="utf-8")


def make_config(tmp: Path, upstream: str, **overrides) -> Any:
    from loomy2api.config import load_config

    cfg = load_config(Path(tmp) / "config.json")
    cfg.update({
        "host": "127.0.0.1",
        "port": 0,
        "upstream": upstream,
        "account_base": "http://127.0.0.1:1",     # never contacted in these tests
        "accounts_file": str(Path(tmp) / "accounts.json"),
        "log_dir": str(Path(tmp) / "logs"),
        "sessions_from_client": False,
        "quota_refresh_minutes": 999,
        "max_retries": 2,
        "cooldown_seconds": 60,
        "log_console": False,
    })
    cfg.update(overrides)
    return cfg


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_port(port: int, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                return True
        except OSError:
            time.sleep(0.05)
    return False
