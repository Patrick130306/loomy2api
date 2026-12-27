"""Multi-account pool: session lifecycle, quota tracking, rotation.

Design notes
------------
* One account = one Loomy/iFlytek account = one 14-day session.  Sessions are
  refreshed automatically (password login) before they expire, so a pool keeps
  working unattended.
* Routing strategies:

  ``balance``      pick the account with the most available points (default)
  ``round_robin``  cycle in order
  ``lru``          least recently used

* An account that answers ``401/403`` or reports an exhausted quota is put in
  a cooldown and skipped until it expires; the gateway then retries the request
  on the next account.
* The pool state (sessions, quota) is written back to ``accounts.json``
  atomically.  Passwords live in the same file — keep it out of git
  (``.gitignore`` already covers it).
"""

from __future__ import annotations

import glob
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import constants as C
from .account import (Account, AccountClient, AccountError, generate_password,
                      is_credential_error)
from .model_events import ModelEventLog, classify, is_free
from .upstream import ModelGateway, UpstreamError

__all__ = ["AccountPool", "PoolError", "RateLimitedError"]


class PoolError(RuntimeError):
    pass


class RateLimitedError(PoolError):
    """All otherwise-usable accounts are in a 429 rate-limit cooldown.

    Mapped to HTTP 429 by the gateway so clients apply their normal retry
    semantics instead of seeing a non-retryable 400.
    """

    status = 429


class AccountPool:
    def __init__(self, cfg, logger=None):
        self.cfg = cfg
        self.log = logger or (lambda msg: None)
        self.client = AccountClient(cfg)
        self.gateway = ModelGateway(cfg)
        self._lock = threading.RLock()
        self._save_lock = threading.Lock()
        self._accounts: List[Account] = []
        self._rr_index = 0
        self._rr_lock = threading.Lock()
        #: Session stickiness: ``(session seed, model) -> (account, timestamp)``.
        #: An in-memory routing hint only, guarded by its own lock so slow
        #: session logins never run while holding it.
        self._sticky_lock = threading.RLock()
        self._sticky: Dict[tuple, tuple] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_save = 0.0
        self._dirty = False
        # One login/refresh at a time per account: bootstrap, the keeper and
        # incoming requests now run concurrently, and two logins for the same
        # account would invalidate each other's session.
        self._account_locks: Dict[str, threading.Lock] = {}
        self._account_locks_guard = threading.Lock()
        #: Accounts with a background re-login in flight (see
        #: :meth:`schedule_recovery`), so a burst of failed requests does not
        #: start a burst of logins that invalidate each other.
        self._recovering: set = set()
        self._recovering_lock = threading.Lock()
        self._recovery_threads: List[threading.Thread] = []
        #: Ids any account has ever reported, persisted under ``known_models``
        #: so a withdrawn entitlement is still recognised as a real model.
        self._seen_models: set = set()
        self._file = cfg.path("accounts_file", "accounts.json")
        # Entitlement history, kept beside the accounts file so it travels with
        # the deployment.  ``accounts.json`` only holds the *current* list, so
        # without this a downgrade that later reverses leaves no trace.
        self.model_events = ModelEventLog(
            self._file.parent / "model_events.jsonl")
        #: When the catalogue was last probed, so the keeper can re-check on a
        #: slow cadence instead of only at startup.
        self._last_model_probe = 0.0
        #: Set by the panel's refresh button; the keeper honours it on its next
        #: wake-up instead of blocking a request thread on a pool-wide probe.
        self._probe_requested = threading.Event()
        self._probe_thread: Optional[threading.Thread] = None
        #: Team identity (personal / team) probe state.
        self._last_team_probe = 0.0
        self._team_probe_requested = threading.Event()
        self._team_thread: Optional[threading.Thread] = None
        self._password_thread: Optional[threading.Thread] = None
        self._heal_thread: Optional[threading.Thread] = None
        #: 冷却自愈探测里触发过后台重登的账号 → 上次触发时间（网络异常时避免每 10s 狂打登录）
        self._heal_recovery_at: Dict[str, float] = {}
        self.load()

    def _account_lock(self, name: str) -> threading.Lock:
        with self._account_locks_guard:
            lock = self._account_locks.get(name)
            if lock is None:
                lock = self._account_locks[name] = threading.Lock()
            return lock

    # ------------------------------------------------------------ storage

    def load(self) -> None:
        raw: object = {}
        if self._file.exists():
            try:
                raw = json.loads(self._file.read_text(encoding="utf-8"))
            except Exception as exc:                    # noqa: BLE001
                raise PoolError(f"{self._file} 解析失败 / parse error: {exc}") from exc

        items = raw.get("accounts") if isinstance(raw, dict) else raw
        persisted_known = raw.get("known_models") if isinstance(raw, dict) else None
        accounts: List[Account] = []
        for idx, item in enumerate(items or []):
            if isinstance(item, dict):
                accounts.append(Account.from_dict(item, idx))

        if self.cfg.get("sessions_from_client", True):
            accounts.extend(self._client_accounts(existing=accounts))

        with self._lock:
            # keep runtime stats across reloads for same-named accounts
            previous = {a.name: a for a in self._accounts}
            for acc in accounts:
                old = previous.get(acc.name)
                if old is not None:
                    acc.requests, acc.points_used, acc.failures = (
                        old.requests, old.points_used, old.failures)
                    acc.last_used, acc.last_error = old.last_used, old.last_error
                    acc.cooldown_until = old.cooldown_until
                    acc.cooldown_reason = old.cooldown_reason
                    if not acc.team_identity and old.team_identity:
                        acc.team_identity = old.team_identity
                        acc.team_checked_at = old.team_checked_at
                        acc.team_balance = old.team_balance
                    if acc.expire_at == 0 and old.expire_at:
                        acc.session, acc.expire_at, acc.userid = (
                            old.session, old.expire_at, old.userid)
            self._accounts = accounts
            if isinstance(persisted_known, list):
                self._seen_models.update(str(m) for m in persisted_known)

        self.log(f"账号池载入 {len(accounts)} 个账号"
                 + (f"（{', '.join(a.name for a in accounts)}）" if accounts else ""))

    def _client_accounts(self, existing: Sequence[Account]) -> List[Account]:
        """Import sessions from any installed desktop client (read-only).

        These are *derived* accounts: they are never written back to
        accounts.json (the client owns that file), and an import that collides
        with a configured account by session or by name is skipped.
        """
        pattern = os.path.join(str(self.cfg.get("client_root") or C.CLIENT_PUBLIC_ROOT),
                               "*", "userData", "auth-session.json")
        found: List[Account] = []
        known_sessions = {a.session for a in existing if a.session}
        known_names = {a.name for a in existing}
        # Same *account* reached through two different sessions (the client's
        # session vs. ours) must not become two pool entries: match on userid.
        known_users = {a.userid for a in existing if a.userid}
        for path in glob.glob(pattern):
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:                           # noqa: BLE001
                continue
            session = str(data.get("session") or "")
            userid = str(data.get("userid") or "")
            if not session or session in known_sessions:
                continue
            if userid and userid in known_users:
                continue
            name = f"desktop-{str(data.get('phone') or 'unknown')[-4:]}"
            if name in known_names:
                continue
            created = int(data.get("updatedAt") or 0)
            # the client stores milliseconds since epoch; sessions last 14 days
            expire = (created // 1000 + C.SESSION_EXPIRE_SECONDS) if created else 0
            found.append(Account(
                name=name,
                loginid=str(data.get("phone") or ""),
                session=session, userid=userid,
                expire_at=expire, obtained_at=created // 1000, source="client",
                persist=False,
            ))
            known_sessions.add(session)
            known_names.add(name)
            if userid:
                known_users.add(userid)
            self.log(f"发现桌面客户端登录态：{path}")
        return found

    def save(self, *, force: bool = False) -> None:
        now = time.time()
        with self._lock:
            if not force and (now - self._last_save) < 5:
                self._dirty = True
                return
            self._dirty = False
            self._last_save = now
            payload = {
                "accounts": [a.to_dict() for a in self._accounts if a.persist],
                # Grows only: lets a later request for a withdrawn model be
                # recognised as "entitlement lost" rather than "unknown id".
                "known_models": sorted(self._seen_models),
            }
        # Batch actions (e.g. setting passwords concurrently) save from several
        # threads at once; they must not race on the same temp file.
        with self._save_lock:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(self._file.suffix + ".tmp")
            text = json.dumps(payload, ensure_ascii=False, indent=2)
            # Flush + fsync before the atomic replace: a power loss / crash
            # during the write otherwise leaves a zero-filled accounts.json
            # (observed 2026-12-25), and the gateway can no longer start.
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp, self._file)

    def flush(self) -> None:
        """Force a write if a throttled save is pending."""
        if self._dirty:
            self.save(force=True)

    # ------------------------------------------------------------ access

    @property
    def accounts(self) -> List[Account]:
        with self._lock:
            return list(self._accounts)

    def get(self, name: str) -> Optional[Account]:
        for acc in self.accounts:
            if acc.name == name:
                return acc
        return None

    def add_account(self, name: str, loginid: str = "", password: str = "",
                    session: str = "", userid: str = "",
                    identity: Optional[Dict] = None) -> Account:
        if self.get(name):
            raise PoolError(f"账号 {name} 已存在 / account already exists")
        acc = Account(name=name, loginid=loginid, password=password,
                      session=session, userid=userid)
        # bind a device identity at creation time, so the account always looks
        # like one consistent device from its very first request
        acc.identity = dict(identity) if identity else self.client.ensure_identity(acc)
        if session and not acc.expire_at:
            acc.obtained_at = int(time.time())
            acc.expire_at = acc.obtained_at + C.SESSION_EXPIRE_SECONDS
        with self._lock:
            self._accounts.append(acc)
        self.save(force=True)
        return acc

    def update_account(self, name: str, **fields) -> Account:
        """Patch an existing account (loginid / password / enabled).

        ``password_set_at`` is cleared when the password changes so the
        "permanent" badge reflects the new credential's status.
        """
        acc = self.get(name)
        if acc is None:
            raise PoolError(f"没有名为 {name} 的账号 / no such account: {name}")
        for key in ("loginid", "password"):
            if key in fields and fields[key] is not None:
                setattr(acc, key, str(fields[key]))
                if key == "password":
                    # a new credential means the old session belongs to the old
                    # login: force a fresh login on next use
                    acc.session, acc.expire_at = "", 0
                    acc.password_set_at = 0
                    acc.password_verified_at = 0
        if "enabled" in fields and fields["enabled"] is not None:
            acc.enabled = bool(fields["enabled"])
        if "proxy" in fields and fields["proxy"] is not None:
            acc.proxy = str(fields["proxy"] or "").strip()
        self.save(force=True)
        return acc

    def rebind_identity(self, name: str) -> Account:
        """Give the account a brand-new device identity (and log it in again)."""
        acc = self.get(name)
        if acc is None:
            raise PoolError(f"没有名为 {name} 的账号 / no such account: {name}")
        self.client.rebind_identity(acc)
        if acc.loginid and acc.password:
            self.ensure_session(acc, force=True)
        self.save(force=True)
        return acc

    def remove_account(self, name: str) -> bool:
        return self.remove_accounts([name]) > 0

    def remove_accounts(self, names: Sequence[str]) -> int:
        """Delete several accounts with a single atomic save."""
        wanted = {str(n) for n in names if str(n or "").strip()}
        if not wanted:
            return 0
        with self._lock:
            before = len(self._accounts)
            self._accounts = [a for a in self._accounts if a.name not in wanted]
            removed = before - len(self._accounts)
        if removed:
            for name in wanted:
                self._sticky_unbind_account(name)
            self.save(force=True)
        return removed

    # ------------------------------------------------------ session keep

    def set_account_password(self, acc: Account,
                             password: str = "") -> str:
        """Set (or generate) the account's login password upstream.

        The account service only needs a valid session for this, so an account
        that was added via SMS can be upgraded to a password account at any
        time.  The password is persisted in ``accounts.json`` and therefore
        travels with exports.  Returns the password that was set.
        """
        if not acc.session or not acc.session_valid:
            raise PoolError(
                f"账号 {acc.name} 没有有效 session，无法设置密码"
                f"（请先续期或用验证码重新登录）")
        if not acc.persist:
            raise PoolError(
                f"账号 {acc.name} 来自桌面客户端，密码无法保存到本机账号文件；"
                f"请在面板里用「导入账号」把它复制为独立账号后再设置密码")
        if not acc.loginid:
            raise PoolError(
                f"账号 {acc.name} 没有手机号，密码登录无从使用；请先补充 loginid")
        new_password = password or generate_password()
        self.client.set_password(acc.session, new_password, acc.identity or None,
                                 proxy=acc.proxy)
        acc.password = new_password
        acc.password_set_at = int(time.time())
        acc.password_verified_at = 0

        # "update/pwd succeeded" is not proof the password works: the service
        # has been observed to accept it while ``byPwd`` still answers
        # ``0200103 账号鉴权失败``.  Prove it with a real login before calling
        # the account permanent — otherwise it silently fails at expiry.
        try:
            got = self.client.login_by_password(
                acc.loginid, new_password, acc.identity or None, proxy=acc.proxy)
        except AccountError as exc:
            # The upstream accepted the change but rejects the new password at
            # login.  Keeping ``password_set_at`` here made the panel advertise
            # this account as "permanent" (到期自动续期) while the stored
            # credential was already unusable — the account then died silently
            # at its next expiry.  Clearing the stamp makes the UI say what is
            # true: no verified password.
            acc.password_set_at = 0
            acc.password_verified_at = 0
            self.save(force=True)
            raise PoolError(
                f"账号 {acc.name} 密码已设置，但用新密码登录验证失败：{exc}。"
                f"该账号仍不是永久账号，请在面板重试或检查密码规则") from exc
        acc.password_verified_at = int(time.time())
        acc.login_blocked_until = 0.0
        # A successful login hands back a fresh session; keep it.
        if got.get("session"):
            acc.session = got["session"]
            acc.userid = got.get("userid") or acc.userid
            acc.obtained_at = int(time.time())
            acc.expire_at = acc.obtained_at + C.SESSION_EXPIRE_SECONDS
        self.save(force=True)
        self.log(f"账号 {acc.name} 已设置登录密码并验证通过（升级为可自动续期账号）")
        return new_password

    def verify_password(self, acc: Account) -> bool:
        """Prove the stored password works by logging in with it.

        Returns True and refreshes the session on success; on failure the
        password stays stored but is no longer treated as permanent.  Never
        raises: callers use this as a health check.
        """
        if not (acc.loginid and acc.password):
            return False
        try:
            got = self.client.login_by_password(
                acc.loginid, acc.password, acc.identity or None, proxy=acc.proxy)
        except Exception as exc:                         # noqa: BLE001
            acc.password_verified_at = 0
            if is_credential_error(exc):
                acc.login_blocked_until = time.time() + float(
                    self.cfg.get("login_blocked_seconds") or 600)
            self.log(f"账号 {acc.name} 密码验证失败：{exc}")
            self.save()
            return False
        acc.password_verified_at = int(time.time())
        acc.login_blocked_until = 0.0
        if got.get("session"):
            acc.session = got["session"]
            acc.userid = got.get("userid") or acc.userid
            acc.obtained_at = int(time.time())
            acc.expire_at = acc.obtained_at + C.SESSION_EXPIRE_SECONDS
        self.save()
        return True

    def _repair_password(self, acc: Account, *, reason: object) -> bool:
        """Replace a rejected password while the session is still usable.

        ``/userinfo/update/pwd`` only needs a valid session, so an account
        whose *stored* password no longer works can be fixed unattended
        instead of waiting for a human to notice.

        This deliberately bypasses the "don't overwrite an upstream password"
        guard in :meth:`ensure_password`: that guard protects a password we
        have never seen, while here we just proved the one we store is
        rejected.  Returns True only when the new password was set *and*
        proven by a real login (which also yields a fresh session).
        """
        if not bool(self.cfg.get("auto_repair_password", True)):
            return False
        if not acc.persist or not acc.loginid or not acc.session_valid:
            return False
        # Once per account per day.  A repair rotates the upstream password,
        # which logs the account out everywhere else ("顶号"), so a repeat
        # within the window is refused even when the last attempt failed —
        # otherwise a persistently failing repair would rotate all day.
        window = float(self.cfg.get("password_repair_interval_hours") or 24) * 3600
        since = time.time() - (acc.password_repaired_at or 0)
        if acc.password_repaired_at and since < window:
            left = int((window - since) / 3600) or 1
            self.log(f"账号 {acc.name} 今天已尝试过自动改密，"
                     f"{left} 小时后再试（避免反复改密顶号）")
            return False
        acc.password_repaired_at = int(time.time())
        self.log(f"账号 {acc.name} 密码被上游拒绝（{reason}），"
                 f"用现有 session 自动改密")
        try:
            self.set_account_password(acc)
        except Exception as exc:                         # noqa: BLE001
            # Best effort: a failed repair must never break the request that
            # triggered it.  The caller falls back to the existing session.
            self.log(f"账号 {acc.name} 自动改密失败：{exc}")
            self.save()
            return False
        self.log(f"账号 {acc.name} 自动改密成功（新密码已写入 accounts.json）")
        return True

    def ensure_password(self, acc: Account, *, force: bool = False) -> bool:
        """Give a password-less account one while its session still works.

        Called by the keeper shortly before a session expires: without a
        password the account would need an SMS code to come back, which the
        gateway cannot do unattended.  Returns True when a password was set.

        Guarded by ``auto_set_password``: setting *and* proving the password
        each cost a login, which logs the same account out on every other
        device.  ``force`` (panel action) bypasses the guard.
        """
        if not force and not self.auto_set_password():
            return False
        if acc.has_password and not force:
            if acc.password_verified_at:
                return False
            # A stored but unproven password: verify it with a real login
            # before spending a rotation on it.
            if self.verify_password(acc):
                return False
            # The stored password is rejected.  The session may still be good,
            # so rotate the password instead of giving up on the account.
            return self._repair_password(acc, reason="密码验证失败")
        if not acc.session_valid:
            return False
        # Derived accounts (imported from the desktop client) are never written
        # back to accounts.json, so a password set here would be forgotten on
        # restart and rotated again — leave the client's account untouched.
        if not acc.persist:
            return False
        # Never overwrite a password the user set elsewhere: if the account
        # already has one upstream but we don't know it, rotating would break
        # their other login.  The explicit "set password" action can still do
        # it on purpose.
        status = getattr(self.client, "password_status", None)
        if status is not None:
            try:
                if status(acc.session, acc.identity or None):
                    self.log(f"账号 {acc.name} 上游已有密码但本地未保存，"
                             f"跳过自动设置（可在面板手动设置）")
                    return False
            except Exception:                            # noqa: BLE001
                pass                                     # offline: try anyway
        try:
            self.set_account_password(acc)
            return True
        except (AccountError, PoolError) as exc:
            self.log(f"账号 {acc.name} 自动设置密码失败：{exc}")
            return False

    def ensure_session(self, acc: Account, *, force: bool = False) -> Account:
        """Log in / refresh the account session when needed.

        A password-less account cannot renew itself, so before its session
        expires the keeper upgrades it: ``password_set_before_days`` (default
        1) controls how close to expiry that happens.  Once the password is
        stored the account behaves like a permanent one — every later expiry
        is handled by a password login.

        Serialized per account: bootstrap, the keeper and request-time
        ``acquire`` can now run at the same time, and two concurrent logins
        would each invalidate the other's session.
        """
        with self._account_lock(acc.name):
            return self._ensure_session_locked(acc, force=force)

    @staticmethod
    def _login_blocked(acc: Account) -> bool:
        return acc.login_blocked_until > time.time()

    def _login_block_error(self, acc: Account) -> PoolError:
        left = max(1, int(acc.login_blocked_until - time.time()))
        return PoolError(
            f"账号 {acc.name} 的密码被上游拒绝，密码登录已暂停 {left}s"
            f"（session 仍有效时不受影响；请在面板重新设置密码）")

    def _ensure_session_locked(self, acc: Account, *, force: bool) -> Account:
        renew_days = float(self.cfg.get("session_renew_before_days") or 3)
        # 0 disables the automatic upgrade (the account then needs an SMS login)
        upgrade_days = float(self.cfg.get("password_set_before_days")
                             if self.cfg.get("password_set_before_days") is not None
                             else 1)
        needs = force or not acc.session_valid
        if not needs and acc.days_left is not None and acc.days_left < renew_days:
            if not acc.has_password and (
                    upgrade_days <= 0 or acc.days_left > upgrade_days):
                # Still too early to burn the upgrade (or it is disabled);
                # wait until the account is within the configured window.
                return acc
            if not force and self._login_blocked(acc):
                # The stored password was just rejected: retrying now would
                # only extend the upstream lockout.  The session is still
                # valid, so keep using it until the block expires.
                return acc
            needs = True
            self.log(f"账号 {acc.name} session 剩余 {acc.days_left:.1f} 天，提前续期")
        if not needs:
            return acc
        if not force and self._login_blocked(acc):
            # An explicit ``force`` (panel "renew", CLI login) is the user's
            # own decision, so it is allowed through.
            raise self._login_block_error(acc)
        if not acc.has_password or not acc.password_verified_at:
            # last chance: the session still works, so we can set (or prove)
            # a password now and make every future expiry automatic.  Both
            # setting and proving cost a login that kicks other devices, so
            # this only runs when password automation is enabled (an explicit
            # ``force`` from the panel is the user's own decision).
            if acc.session_valid and (force or self.auto_set_password()):
                self.ensure_password(acc)
            # ensure_password may just have proven the password wrong, which
            # starts the block — do not immediately log in again.  A session
            # that still works is worth more than the failed renewal.
            if not force and self._login_blocked(acc):
                if acc.session_valid:
                    self.log(f"账号 {acc.name} 沿用现有 session"
                             f"（剩余 {(acc.days_left or 0):.1f} 天）")
                    return acc
                raise self._login_block_error(acc)
            if (not force and acc.password_verified_at and acc.session_valid
                    and (acc.days_left is None or acc.days_left >= renew_days)):
                # The password was just set (or proven) and its verification
                # login already handed back a fresh session — renewing again
                # would only invalidate it.
                return acc
        if not (acc.loginid and acc.password):
            if not force and acc.session_valid:
                # No stored password (and automation may be off on purpose):
                # the session is still good, so keeping it beats failing.
                self.log(f"账号 {acc.name} 没有保存密码，沿用现有 session"
                         f"（剩余 {(acc.days_left or 0):.1f} 天）")
                return acc
            raise PoolError(
                f"账号 {acc.name} 的 session 不可用且没有账号密码，无法自动重登"
                f"（请在 accounts.json 补 loginid/password，或用 `loomy2api login` 短信登录）")
        try:
            self.client.fill(acc)
        except AccountError as exc:
            # A renewal is an optimisation, not a requirement: as long as the
            # session we already hold still works, a failed re-login must not
            # take the request down with it.
            if is_credential_error(exc):
                acc.password_verified_at = 0
                # A rejected password can be replaced through the still-valid
                # session, which makes the account self-healing again.
                if self._repair_password(acc, reason=exc):
                    acc.last_error = ""
                    self.save()
                    return acc
                acc.login_blocked_until = time.time() + float(
                    self.cfg.get("login_blocked_seconds") or 600)
                acc.last_error = f"login: {exc}"
                self.log(f"账号 {acc.name} 密码被上游拒绝（{exc}），"
                         f"暂停密码登录 {int(acc.login_blocked_until - time.time())}s")
            else:
                acc.last_error = f"login: {exc}"
                self.log(f"账号 {acc.name} 续期失败：{exc}")
            self.save()
            if acc.session_valid and not force:
                # Implicit renewal (routing, the keeper): the session we hold
                # still works, so keep serving on it.  The block above stops
                # the next attempt from piling on.
                self.log(f"账号 {acc.name} 沿用现有 session"
                         f"（剩余 {(acc.days_left or 0):.1f} 天）")
                return acc
            if acc.session_valid:
                # An explicit renewal (panel "续期重登", CLI login) must not
                # report success: nothing was renewed.  Silence here is what
                # made the button look like it worked while the password stayed
                # rejected and the expiry kept closing in.
                if acc.has_password:
                    reason = ("自动改密已被配置关闭（auto_repair_password=false）"
                              if not bool(self.cfg.get("auto_repair_password", True))
                              else "自动改密失败，请查看日志")
                    raise PoolError(
                        f"账号 {acc.name} 的密码被上游拒绝，续期失败：{reason}。"
                        f"现有 session 仍可用（剩余 {(acc.days_left or 0):.1f} 天），"
                        f"请在本弹窗点「重设密码」——它用当前 session 直接改密并"
                        f"跑一次真实登录验证，session 到期后才能自动续期。")
                raise PoolError(
                    f"账号 {acc.name} 续期失败：{exc}。"
                    f"现有 session 仍可用（剩余 {(acc.days_left or 0):.1f} 天）。")
            raise PoolError(
                f"账号 {acc.name} 的 session 已失效且无法重新登录：{exc}"
                f"（请在面板重新设置密码或短信登录）") from exc
        # a successful password login is the strongest proof the password works
        if acc.has_password:
            acc.password_verified_at = int(time.time())
        acc.login_blocked_until = 0.0
        acc.last_error = ""
        # A fresh session may be the first chance to learn the team context
        # (e.g. restored accounts whose cached team state is missing).
        if not acc.team_identity:
            try:
                data = self.gateway.user_identity(acc.session, proxy=acc.proxy)
                self.record_team_identity(acc, data)
            except Exception as exc:                    # noqa: BLE001
                acc.team_error = str(exc)[:200]
        self.save()
        self.log(f"账号 {acc.name} 登录成功 userid={acc.userid} "
                 f"session={acc.session[:8]}… 剩余 {(acc.days_left or 0):.1f} 天")
        return acc

    def refresh_quota(self, acc: Account, *, relogin: bool = True) -> Account:
        """Refresh one account's points; never raises.

        This runs from the panel, the CLI and the background keeper — any of
        which can be offline, behind a dead proxy, or talking to an upstream
        that is simply down. A failed refresh must degrade to "quota unknown",
        not crash the caller (a socket/DNS error is *not* an UpstreamError).

        A session the upstream rejects is re-obtained when possible: the
        points endpoint answers HTTP 200 with ``code=100002 登录已失效`` for a
        dead session, so without this the account would sit at "quota unknown"
        forever while its stored password was perfectly good.
        """
        if not acc.session and not (relogin and acc.has_password):
            return acc
        acc.quota_checked_at = time.time()
        try:
            quota = self._read_quota_with_retry(acc)
        except UpstreamError as exc:
            if getattr(exc, "banned", False):
                # The upstream disabled this account.  Re-login cannot help, so
                # flag it and stop retrying it every cycle (which only spammed
                # the log); the flag also renders in the panel's status column.
                self.mark_banned(acc, str(exc))
                return acc
            if exc.status not in (401, 403):
                acc.last_error = f"quota: {exc}"
                self.log(f"账号 {acc.name} 额度查询失败：{exc}")
                return acc
            # 401/403 that survived the retries.  Under burst load the upstream
            # also comes back with a *fake* 401 ("登录已失效") while the session
            # is fine, and reacting to a single one kicks off a re-login that
            # invalidates the session a parallel request is still using — the
            # "顶号" login storm.  Demand a run of consecutive faults first.
            acc.quota_auth_faults = getattr(acc, "quota_auth_faults", 0) + 1
            need = int(self.cfg.get("quota_auth_faults_before_relogin") or 2)
            if acc.quota_auth_faults < max(1, need):
                self.log(f"账号 {acc.name} 额度读取连续 401（{acc.quota_auth_faults}/{need}），"
                         f"暂不重登")
                acc.last_error = f"quota: {exc}"
                return acc
            self.log(f"账号 {acc.name} session 被上游拒绝（HTTP {exc.status}）")
            if not (relogin and acc.has_password):
                # No way back in without an SMS code.  Forgetting the session
                # here made the account unrecoverable *and* erased the only
                # evidence that it ever worked: keep it and let routing skip
                # the account (``session_valid`` already accounts for expiry,
                # and a rejected session fails the next request anyway, which
                # is where the cooldown belongs).
                acc.last_error = f"quota: {exc}（session 被拒，无法自动重登）"
                self.log(f"账号 {acc.name} 没有可用的密码，保留 session 记录"
                         f"（请用验证码重新登录）")
                return acc
            # Try the re-login FIRST and only overwrite the session on success.
            # Clearing it up front meant a rejected password left the account
            # with neither a session nor a usable password — and no record of
            # which session it used to hold.
            previous = (acc.session, acc.expire_at, acc.obtained_at)
            relogged_in = False
            try:
                # ``force``: the session is still marked valid (it has not
                # expired yet), so an unforced call would decide nothing needs
                # doing and return without logging in.
                self.ensure_session(acc, force=True)
                relogged_in = True
                quota = self.gateway.quota(acc.session, proxy=acc.proxy)
            except UpstreamError as relogin_exc:
                if getattr(relogin_exc, "banned", False):
                    # the session was just unusable, but a fresh login succeeds
                    # and *then* the quota read reveals the ban — flag it here
                    # too, otherwise it stays in the "session expired" cycle.
                    self.mark_banned(acc, str(relogin_exc))
                    return acc
                acc.last_error = f"quota: {exc}; relogin: {relogin_exc}"
                self.log(f"账号 {acc.name} 额度查询失败，重登也没成功：{relogin_exc}")
                return acc
            except (AccountError, PoolError) as relogin_exc:
                if not relogged_in:
                    acc.session, acc.expire_at, acc.obtained_at = previous
                acc.last_error = f"quota: {exc}; relogin: {relogin_exc}"
                self.log(f"账号 {acc.name} 额度查询失败，重登也没成功"
                         f"（保留原 session 记录）：{relogin_exc}")
                return acc
            except Exception as relogin_exc:             # noqa: BLE001
                # The login may have succeeded and only the quota read failed
                # (a JSON/socket hiccup).  Rolling the session back then would
                # discard a *fresh, valid* session — and the old one was just
                # invalidated by that very login.
                if not relogged_in:
                    acc.session, acc.expire_at, acc.obtained_at = previous
                acc.last_error = f"quota: {exc}; relogin: {relogin_exc}"
                self.log(f"账号 {acc.name} 额度查询异常（网络？）：{relogin_exc}")
                return acc
        except Exception as exc:                        # noqa: BLE001
            acc.last_error = f"quota: {exc}"
            self.log(f"账号 {acc.name} 额度查询异常（网络？）：{exc}")
            return acc
        acc.balance = quota.get("balance")
        acc.daily_balance = quota.get("daily_balance")
        acc.available = quota.get("available")
        if quota.get("ledger_total") is not None:
            acc.ledger_total = int(quota["ledger_total"])
        acc.quota_updated_at = int(time.time())
        acc.quota_checked_at = acc.quota_updated_at
        acc.quota_auth_faults = 0
        if not (acc.in_cooldown and acc.cooldown_reason == "quota"):
            acc.last_error = ""
        return acc

    def _read_quota_with_retry(self, acc: Account) -> Dict[str, Any]:
        """Read the quota, retrying the *transient* faults the upstream emits.

        A burst of requests makes the upstream answer a plain read with a 401
        ("登录已失效，请重新登录") or an HTTP-200 business error ("系统内部错误")
        even though the session is perfectly valid; a single-sample probe comes
        back clean.  Retry a couple of times before letting the error through,
        so a blip neither drops the session nor spams the log.  A *ban* is
        never retried — it is a real verdict, not a blip.
        """
        attempts = max(0, int(self.cfg.get("auth_retry_attempts") or 0))
        pause = float(self.cfg.get("auth_retry_pause") or 0)
        last: Optional[UpstreamError] = None
        for i in range(attempts + 1):
            try:
                return self.gateway.quota(acc.session, proxy=acc.proxy)
            except UpstreamError as exc:
                if not self._is_transient_read_fault(exc):
                    raise
                last = exc
                if i < attempts and pause:
                    time.sleep(pause)
        assert last is not None
        raise last

    @staticmethod
    def _is_transient_read_fault(exc: UpstreamError) -> bool:
        """True for the read faults that clear on a retry.

        Covers a (possibly fake) expired session (401/403), the upstream's own
        hiccups (5xx), rate-limit/timeout (408/429) — and **200**: a business
        error delivered with HTTP 200 (e.g. "系统内部错误") carries status 200,
        because ``_check_payload`` only raises when the envelope *is* an error,
        so a 200 here means the upstream itself failed, not that we read a value
        wrong.  A ban is never transient.
        """
        if getattr(exc, "banned", False):
            return False
        return exc.status in (200, 401, 403, 408, 429, 500, 502, 503, 504)

    def mark_banned(self, acc: Account, reason: str = "") -> None:
        """Flag an upstream-disabled (banned) account and take it out of use.

        Only logs/persists on the first observation so the 30-minute quota
        poll does not spam the log with the same line.
        """
        first = not acc.banned
        acc.banned = True
        if not acc.banned_at:
            acc.banned_at = int(time.time())
        acc.last_error = reason or acc.last_error
        if first:
            self._sticky_unbind_account(acc.name)
            self.log(f"账号 {acc.name} 被上游停用，已标记为封禁并停止使用"
                     f"（{acc.last_error}）")
            self.save(force=True)

    # ------------------------------------------------------- health check

    def check_account(self, acc: Account, *, force: bool = False) -> Dict[str, Any]:
        """Probe one account and repair it when possible.

        Used by the panel's "check the pool" action.  Unlike ``acquire`` this
        is explicit: the user asked for a verdict, so it never raises and
        reports every step that was attempted.

        Order matters:

        1. a missing expiry timestamp is treated as "needs a login" — a
           session without ``expire_at`` cannot be scheduled for renewal, and
           it is how imported/hand-edited rows end up never renewing;
        2. a live session gets its quota read (cheap, no side effects);
        3. if the quota read is rejected (401) or the session is missing, log
           in again — which also rotates a rejected password when possible;
        4. finally, read the quota again so the caller gets a real balance.
        """
        result: Dict[str, Any] = {
            "name": acc.name,
            "ok": False,
            "action": "none",
            "before_days": acc.days_left,
            "error": "",
        }
        if not acc.enabled:
            result["action"] = "skipped"
            result["error"] = "账号已禁用"
            return result
        if acc.banned:
            # already flagged upstream-disabled — report without a round-trip
            result["action"] = "banned"
            result["error"] = acc.last_error or "已被上游停用（封禁）"
            return result
        if not (acc.loginid and acc.password):
            result["action"] = "skipped"
            result["error"] = "没有账号密码，无法自动重登（需要短信登录）"
            return result

        needs_login = force or not acc.session_valid or acc.days_left is None
        if not needs_login:
            try:
                self.gateway.quota(acc.session, proxy=acc.proxy)
            except UpstreamError as exc:
                if getattr(exc, "banned", False):
                    # re-login cannot undo an upstream ban — report it plainly
                    self.mark_banned(acc, str(exc))
                    result["action"] = "banned"
                    result["error"] = str(exc)
                    result["ok"] = False
                    self.save(force=True)
                    return result
                if exc.status in (401, 403):
                    needs_login = True
                    result["error"] = "session 被上游拒绝"
                else:
                    result["error"] = f"额度查询失败：{exc}"
            except Exception as exc:                     # noqa: BLE001
                result["error"] = f"额度查询异常：{exc}"

        if needs_login:
            try:
                self.ensure_session(acc, force=True)
                result["action"] = "relogin"
                result["error"] = ""
            except (AccountError, PoolError) as exc:
                result["error"] = str(exc)
                self.save()
                return result
        else:
            result["action"] = "quota"

        self.refresh_quota(acc)
        result["after_days"] = acc.days_left
        result["available"] = acc.available
        result["ok"] = bool(acc.session_valid) and acc.available != 0
        if not result["ok"] and not result["error"]:
            result["error"] = "额度为 0" if acc.available == 0 else "session 仍不可用"
        self.save()
        return result

    def check_all(self, *, force: bool = False,
                  names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """Health-check every enabled account, concurrently.

        Each probe is a couple of network round-trips, so a 40-account pool
        would take minutes serially.  Results keep the pool's order.
        """
        wanted = set(names) if names else None
        targets = [a for a in self.accounts
                   if a.enabled and (wanted is None or a.name in wanted)]
        if not targets:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
            results = list(pool.map(
                lambda a: self._check_guarded(a, force), targets))
        self.save(force=True)
        return results

    def _check_guarded(self, acc: Account, force: bool) -> Dict[str, Any]:
        try:
            return self.check_account(acc, force=force)
        except Exception as exc:                         # noqa: BLE001
            # One account must never abort the batch.
            return {"name": acc.name, "ok": False, "action": "error",
                    "error": str(exc)}

    # ------------------------------------------------------------ routing

    def usable(self, exclude: Sequence[str] = (), model: str = "") -> List[Account]:
        rows = [a for a in self.accounts
                if a.enabled and not a.banned and not a.in_cooldown
                and a.name not in exclude
                and a.session_valid and a.available != 0]
        if self.daily_only():
            # Only the daily grant may be spent.  An account whose grant is
            # used up is skipped entirely, so the permanent balance survives
            # the cycle reset instead of being drained by routing.
            rows = [a for a in rows if (a.daily_balance or 0) > 0]
        rows = [a for a in rows if self.serves_model(a, model)]
        if rows and self.exclude_downgraded():
            # A downgraded account still serves its own models perfectly well,
            # so this is a *preference*, never a correctness rule: skipping
            # them keeps paid traffic on the accounts that hold the
            # entitlements.  ``serves_model`` above already guarantees each
            # candidate can answer the requested id, so if the preference
            # leaves nobody, fall back rather than fail the request — with
            # 60 accounts holding different subsets, "everyone lacks some paid
            # model" is the normal state, not an outage.
            preferred = [a for a in rows if not self.is_downgraded(a)]
            if preferred:
                rows = preferred
        return rows

    def exclude_downgraded(self) -> bool:
        """True when routing should skip accounts cut back to the free tier."""
        return bool(self.cfg.get("exclude_downgraded", True))

    def is_downgraded(self, acc: Account) -> bool:
        """Whether ``acc`` has lost a paid model the rest of the pool serves.

        Judged against the *other* accounts' union, not by counting entries:
        the upstream renames and splits its free models (one ``spark-x2.6``
        became ``spark-x2.6-low`` + ``spark-x2.6-4b``), so "how many models"
        says nothing about entitlement.

        An unknown catalogue (``None``) is never downgraded — there is no
        evidence yet — and an account holding every paid model in the pool
        obviously is not.
        """
        if acc.models is None or not acc.models:
            return False
        own = set(acc.models)
        paid = self._paid_union(exclude=acc)
        if not paid:
            return False
        return any(m not in own for m in paid)

    def _paid_union(self, exclude: Optional[Account] = None) -> set:
        """Paid ids served by an enabled account other than ``exclude``.

        Recomputed per call: it is a handful of set unions over a pool of tens
        of accounts, and a cache would go stale the moment any account's
        catalogue changes — which happens from the probe thread, from request
        handling on substitution, and from panel edits.
        """
        seen = set()
        for acc in self.accounts:
            if acc is exclude or not acc.enabled or not acc.models:
                continue
            seen.update(m for m in acc.models if not is_free(m))
        return seen

    def serves_model(self, acc: Account, model: str) -> bool:
        """Whether ``acc`` is entitled to ``model``.

        The upstream scopes ``/models`` per account and *silently substitutes*
        its default when asked for an id the account lacks — HTTP 200, no error,
        a different ``model`` in the response.  Routing by that id would
        therefore degrade the caller's output invisibly, so an account whose
        own catalogue is known to omit it is skipped.

        Filtering only applies to ids the pool has actually seen somewhere.
        An id *no* account lists may be a typo, a model the caller made up, or
        something the upstream added since the last probe — this pool cannot
        tell, and guessing "not entitled" would turn a previously working
        pass-through request into a 502.  Those go upstream as-is, which is
        also what the verbatim-model contract promises.
        """
        name = str(model or "").strip()
        known = acc.models
        # An account the upstream says may use *nothing* gets no traffic at
        # all — including the pass-through path below, which otherwise lets
        # any id through for accounts with an unknown catalogue.
        if known is not None and not known:
            return False
        if not name:
            return True
        if known is None:
            return True
        if name in known:
            return True
        return name not in self._known_models()

    def _known_models(self) -> set:
        """Every model id this pool has **ever** seen an account report.

        Persisted, and never shrinks.  That distinction matters: once the
        upstream withdraws an id from every account, the current catalogues no
        longer mention it — but it is still a real model, not a typo, so a
        request for it must fail loudly instead of being passed through to be
        silently substituted.  Only ids never seen anywhere are treated as
        caller-supplied and forwarded verbatim.
        """
        with self._lock:
            seen = set(self._seen_models)
        for acc in self.accounts:
            if acc.models:
                seen.update(acc.models)
        return seen

    def model_accounts(self, model: str) -> List[Account]:
        """Accounts currently entitled to ``model`` (for the CLI / panel)."""
        return [a for a in self.accounts
                if a.enabled and not a.banned and self.serves_model(a, model)]

    def daily_only(self) -> bool:
        """True when routing must stay inside the daily (activity) grant."""
        return bool(self.cfg.get("daily_only"))

    def auto_set_password(self) -> bool:
        """True when the keeper may give password-less accounts one.

        Disabled on mobile by default: rotating a password logs the same
        account out on any other device ("顶号").
        """
        return bool(self.cfg.get("auto_set_password", True))

    def _decayed_rate_limit_score(self, acc: Account, now: float) -> float:
        """Recent 429 score with exponential decay (half-life from config)."""
        score = float(acc.rate_limit_score or 0.0)
        if score <= 0.0:
            return 0.0
        if not acc.rate_limit_updated_at:
            return score
        half_min = float(self.cfg.get("rate_limit_score_half_life_minutes") or 60)
        if half_min <= 0:
            return score
        elapsed = max(0.0, now - float(acc.rate_limit_updated_at))
        return score * (0.5 ** (elapsed / (half_min * 60.0)))

    def note_rate_limit(self, acc: Account) -> None:
        """Record one 429 on ``acc`` for weighted routing (decays over time)."""
        now = time.time()
        acc.rate_limit_score = self._decayed_rate_limit_score(acc, now) + 1.0
        acc.rate_limit_updated_at = int(now)
        acc.rate_limit_count = int(acc.rate_limit_count or 0) + 1

    # ---------------------------------------------------- session stickiness

    def _sticky_ttl(self) -> float:
        raw = self.cfg.get("session_sticky_ttl_seconds")
        try:
            ttl = 3600.0 if raw is None or raw == "" else float(raw)
        except (TypeError, ValueError):
            ttl = 3600.0
        return max(0.0, ttl)

    def _sticky_max(self) -> int:
        raw = self.cfg.get("session_sticky_max")
        try:
            cap = 2000 if raw is None or raw == "" else int(raw)
        except (TypeError, ValueError):
            cap = 2000
        return max(1, cap)

    def _sticky_prune(self, now: Optional[float] = None) -> None:
        """Drop expired bindings and cap the table (caller holds the lock)."""
        if not self._sticky:
            return
        now = time.time() if now is None else now
        ttl = self._sticky_ttl()
        expired = [key for key, (_name, updated) in self._sticky.items()
                   if now - updated > ttl]
        for key in expired:
            self._sticky.pop(key, None)
        cap = self._sticky_max()
        if len(self._sticky) > cap:
            oldest = sorted(self._sticky.items(),
                            key=lambda item: item[1][1])
            for key, _value in oldest[:len(self._sticky) - cap]:
                self._sticky.pop(key, None)

    def _sticky_lookup(self, session: str, model: str) -> Optional[str]:
        if not session:
            return None
        key = (session, model or "")
        with self._sticky_lock:
            entry = self._sticky.get(key)
            if entry is None:
                return None
            name, updated = entry
            if time.time() - updated > self._sticky_ttl():
                self._sticky.pop(key, None)
                return None
            return name

    def _sticky_bind(self, session: str, model: str,
                     account_name: str) -> None:
        if not session:
            return
        now = time.time()
        with self._sticky_lock:
            self._sticky[(session, model or "")] = (account_name, now)
            self._sticky_prune(now)

    def _sticky_unbind_account(self, account_name: str) -> None:
        with self._sticky_lock:
            stale = [key for key, (name, _updated) in self._sticky.items()
                     if name == account_name]
            for key in stale:
                self._sticky.pop(key, None)

    def _ordered(self, candidates: Sequence[Account]) -> List[Account]:
        """Order candidates by the configured strategy (best first)."""
        strategy = str(self.cfg.get("strategy") or "balance").lower()
        if strategy == "round_robin":
            with self._rr_lock:
                start = self._rr_index % max(1, len(candidates))
                self._rr_index = (start + 1) % max(1, len(candidates))
            return list(candidates[start:]) + list(candidates[:start])
        if strategy == "lru":
            return sorted(candidates, key=lambda a: a.last_used or 0)
        if strategy in ("daily", "activity"):
            # Spend the expiring daily grant first: an unused daily balance is
            # lost at the cycle reset, while the permanent balance carries over.
            return sorted(candidates, key=lambda a: (
                a.daily_balance if a.daily_balance is not None else -1,
                a.available if a.available is not None else 0,
                -a.last_used), reverse=True)
        if strategy == "permanent":
            # The opposite: drain permanent points first and keep the daily
            # grant for accounts that are about to reset.
            return sorted(candidates, key=lambda a: (
                a.balance if a.balance is not None else -1,
                -a.last_used), reverse=True)
        if strategy == "weighted":
            # Random, but richer accounts are picked more often: spreads load
            # without letting a low-balance account run dry early.  Accounts
            # that recently hit 429 are weighted down too, so bursts of "model
            # service busy" naturally move traffic to healthy accounts (fewer
            # account switches = better prefix-cache reuse).
            # Weighted-random permutation (Efraimidis–Spirakis): pick the
            # LARGEST keys (`reverse=True`); the previous ascending order
            # preferred low-weight accounts — exactly backwards.
            import random as _random
            now = time.time()
            penalty = max(0.0, float(
                self.cfg.get("rate_limit_weight_penalty") or 0.0))

            def weight(acc: Account) -> float:
                available = acc.available if acc.available is not None else 1
                base = max(1.0, float(available))
                score = self._decayed_rate_limit_score(acc, now)
                return base / (1.0 + score * penalty)

            return sorted(candidates, key=lambda a: _random.random() **
                          (1.0 / weight(a)), reverse=True)
        # balance
        return sorted(candidates, key=lambda a: (
            a.available if a.available is not None else 10**9,
            -a.last_used), reverse=True)

    def acquire(self, exclude: Sequence[str] = (), model: str = "",
                session: str = "") -> Account:
        """Return the next usable account whose session is guaranteed valid.

        A candidate whose renewal fails is skipped and the next one is tried:
        one account with a rejected password must never fail the whole request
        while the pool still holds healthy accounts.

        ``model`` restricts the pool to accounts the upstream told us are
        entitled to it — see :meth:`serves_model` for why that matters.

        ``session`` is an opaque, account-independent conversation seed.  When
        sticky routing is enabled and a healthy account is already bound to
        this (session, model), it is promoted ahead of the strategy ordering;
        any failure falls back to normal selection and rebinds to the account
        that actually served the request.
        """
        candidates = self.usable(exclude, model=model)
        requested = str(model or "").strip()
        if not candidates and self.daily_only():
            # "Only spend the activity balance" is an explicit instruction, so
            # falling back to permanent points would be worse than failing.
            raise PoolError(
                "没有账号还有活动余额（已开启「只用活动余额」；"
                "关闭它或等待每日额度重置）")
        if not candidates:
            # Nothing healthy: give single-account setups a chance to self-heal.
            # The model filter still applies — re-login cannot grant an
            # entitlement the upstream never returned, and letting such an
            # account through would answer with a substituted model.
            all_enabled = [a for a in self.accounts
                           if a.enabled and a.name not in exclude
                           and not (a.in_cooldown
                                    and a.cooldown_reason in ("quota", "rate_limit"))
                           and self.serves_model(a, model)]
            if all_enabled:
                candidates = all_enabled
                self.log("没有健康账号，尝试对现有账号续期/重登")
            else:
                rate_limited = [a for a in self.accounts
                                if a.enabled and a.in_cooldown
                                and a.cooldown_reason == "rate_limit"
                                and self.serves_model(a, model)]
                if rate_limited:
                    raise RateLimitedError(
                        f"账号池全部处于 429 限流冷却（{len(rate_limited)} 个账号），"
                        f"请稍后重试")
                if requested and requested in self._known_models():
                    # Only now is the pool genuinely unable to serve this id:
                    # healthy AND self-heal candidates have both run out.  Saying
                    # so before trying to re-login turned a recoverable cooldown
                    # into a hard 400.
                    known = self.model_accounts(model)
                    if known:
                        raise PoolError(
                            f"没有可用账号能提供模型 {requested}（"
                            f"{len(known)} 个账号有权限，但都在冷却/余额不足/会话失效）")
                    raise PoolError(
                        f"账号池里没有账号有模型 {requested} 的权限"
                        f"（上游可能已回收该权益；用 models 命令核对）")
                raise PoolError("账号池里没有可用账号（accounts.json 为空或全部禁用）")

        ordered = self._ordered(candidates)
        sticky = bool(session) and bool(self.cfg.get("session_sticky", True))
        if sticky:
            bound = self._sticky_lookup(session, model)
            if bound:
                for idx, acc in enumerate(ordered):
                    if acc.name == bound:
                        if idx:
                            ordered.insert(0, ordered.pop(idx))
                        break
        last: Optional[Exception] = None
        for acc in ordered:
            try:
                self.ensure_session(acc)
            except (PoolError, AccountError) as exc:
                last = exc
                self.log(f"账号 {acc.name} 不可用，换下一个：{exc}")
                continue
            if self.daily_only() and not (acc.daily_balance or 0) > 0:
                last = PoolError(f"账号 {acc.name} 活动余额已用尽")
                continue
            acc.last_used = time.time()
            if sticky:
                self._sticky_bind(session, model, acc.name)
            return acc
        raise PoolError(f"没有可用账号：{last}" if last else "没有可用账号")

    def report_success(self, acc: Account, usage: Optional[Dict] = None) -> None:
        acc.requests += 1
        points = (usage or {}).get("points_consumed")
        if isinstance(points, (int, float)):
            spent = int(points)
            acc.points_used += spent
            if acc.available is not None:
                acc.available = max(0, int(acc.available) - spent)
            # Also age the activity grant.  Routing under ``daily_only`` reads
            # ``daily_balance``; leaving it stale kept picking an account whose
            # grant was already spent until the next 30-minute refresh, and the
            # upstream answers those requests with an empty stream.  The daily
            # grant is consumed first, so only the overflow touches the
            # permanent balance.
            if acc.daily_balance is not None:
                used_daily = min(spent, int(acc.daily_balance))
                acc.daily_balance = int(acc.daily_balance) - used_daily
                if acc.balance is not None:
                    acc.balance = max(0, int(acc.balance) - (spent - used_daily))
        acc.last_error = ""
        self.save()

    @staticmethod
    def is_content_rejection(status: int, reason: str = "") -> bool:
        """True when a 403 is the provider's *content inspection*, not auth.

        Such a reply says nothing about the account: the session is still
        valid, so dropping it would force a manual re-login, and cooling the
        account down is pointless because every other account would reject the
        identical request body too.
        """
        if status != 403:
            return False
        return any(marker in (reason or "") for marker in C.CONTENT_FAULT_MARKERS)

    def report_failure(self, acc: Account, status: int, reason: str = "") -> None:
        acc.failures += 1
        acc.last_error = reason or f"HTTP {status}"
        if any(marker in (reason or "") for marker in C.BANNED_MARKERS):
            # the chat endpoint says the account itself is disabled — flag it
            # and drop it from routing instead of cooling down forever
            self.mark_banned(acc, acc.last_error)
            return
        if self.is_content_rejection(status, reason):
            # the payload was rejected, not the credentials — keep the session
            # and leave the account usable for the next (different) request
            self.log(f"账号 {acc.name} HTTP {status} 内容审核拒绝（保留 session，"
                     f"不冷却）：{acc.last_error}")
            self.save()
            return
        # Everything below is an account-level problem: sessions bound to this
        # account must move on instead of walking back into the failure.
        self._sticky_unbind_account(acc.name)
        if status in (401, 403):
            acc.session, acc.expire_at = "", 0
        if status == 402:
            # UTC+8 is fixed by the upstream's business day; using the host's
            # timezone would move the reset when running in Docker or Windows.
            # Shift the epoch into UTC+8 *before* taking the day ordinal: doing
            # it after yields 00:00 of the *current* day — already in the past —
            # for every failure reported between 00:00 and 08:00 Beijing time,
            # which made the cooldown a no-op in exactly that window.
            now = int(time.time())
            next_midnight = ((now + 8 * 3600) // 86400 + 1) * 86400 - 8 * 3600
            acc.failures += 1
            acc.cooldown_until = float(next_midnight)
            acc.cooldown_reason = "quota"
            self.log(f"账号 {acc.name} 额度不足 HTTP 402 → 冷却至北京时间次日 00:00"
                     f"（{acc.last_error}）")
            self.save(force=True)
            return
        if status == 429:
            # 上游「模型服务当前繁忙」是账号级的模型服务限流。  单独的
            # 冷却原因：额度读取成功不代表模型服务已经恢复，所以自愈线程
            # 不能因为 quota 读取成功就提前解除它（否则每几秒又撞一次 429）。
            cooldown = float(self.cfg.get("rate_limit_cooldown_seconds") or 60)
            acc.cooldown(cooldown, acc.last_error)
            acc.cooldown_reason = "rate_limit"
            self.note_rate_limit(acc)
            self.log(f"账号 {acc.name} 触发限流 HTTP 429 → 冷却 {cooldown:.0f}s"
                     f"（{acc.last_error}）")
            self.save()
            return
        cooldown = float(self.cfg.get("cooldown_seconds") or 300)
        acc.cooldown(cooldown, acc.last_error)
        self.log(f"账号 {acc.name} 失败 HTTP {status} → 冷却 {cooldown:.0f}s（{acc.last_error}）")
        self.save()
        if status in (401, 403) and acc.has_password:
            # Repair out of band: the request that hit this must move on to
            # another account immediately, and a burst of failures must not
            # turn into a burst of concurrent logins (they invalidate each
            # other's session).
            self.schedule_recovery(acc)

    def report_no_output(self, acc: Account, reason: str = "上游流无输出") -> None:
        """Record an empty upstream stream without cooling the account down.

        Unlike a rejected session, "the stream ended without a token" is often
        a model-side hiccup: the request should move to another account, but
        benching this one for the whole cooldown window would shrink the pool
        for a failure it may not have caused.
        """
        acc.failures += 1
        acc.last_error = reason
        self._sticky_unbind_account(acc.name)
        self.save()

    def schedule_recovery(self, acc: Account) -> None:
        """Re-login a dead-session account in the background.

        The keeper only wakes every ``quota_refresh_minutes`` (30 by default),
        so without this a rejected session stays unusable — and keeps being
        retried as an "empty stream" — for up to half an hour.  Recovery is
        deliberately asynchronous: the caller is mid-request and must not wait
        for two upstream round-trips.
        """
        if not acc.has_password or not acc.persist:
            return
        with self._recovering_lock:
            if acc.name in self._recovering:
                return
            self._recovering.add(acc.name)

        def run() -> None:
            try:
                self.ensure_session(acc, force=True)
                self.refresh_quota(acc)
                acc.clear_cooldown()
                acc.last_error = ""
                self.log(f"账号 {acc.name} 后台重登成功，已恢复可用")
            except (PoolError, AccountError, UpstreamError) as exc:
                self.log(f"账号 {acc.name} 后台重登失败：{exc}")
            except Exception as exc:                    # noqa: BLE001
                self.log(f"账号 {acc.name} 后台重登异常：{exc}")
            finally:
                with self._recovering_lock:
                    self._recovering.discard(acc.name)
                self.save(force=True)

        thread = threading.Thread(target=run, name=f"recover-{acc.name}",
                                  daemon=True)
        self._recovery_threads = [t for t in self._recovery_threads if t.is_alive()]
        self._recovery_threads.append(thread)
        thread.start()

    def wait_recovery(self, timeout: float = 10.0) -> None:
        """Block until background re-logins finish (tests / clean shutdown)."""
        for thread in list(self._recovery_threads):
            thread.join(timeout)

    # ------------------------------------------------------ model entitlements

    def _note_models_locked(self, acc: Account, new: Sequence[str]) -> None:
        """Record an entitlement transition for ``acc``.

        Caller holds ``acc.models_lock``.  Only paid models are compared (see
        ``model_events.classify``): the upstream renames and splits its free
        ones, so a ``spark-x2.6`` → ``spark-x2.6-low`` shuffle is not a change
        worth an entry.

        ``acc.models is None`` means the catalogue was never fetched — that is
        the baseline, not a transition, so it produces no event.
        """
        if acc.models is None:
            return
        event = classify(acc.models, new)
        if not event:
            return
        entry = self.model_events.record(acc.name, event, acc.models, new)
        if event == "downgrade":
            self.log(f"账号 {acc.name} 被上游降级：失去 {', '.join(entry['lost'])}"
                     f"（现可用 {len(new)} 个模型，已记入降级历史）")
        else:
            self.log(f"账号 {acc.name} 权限已恢复：新增 {', '.join(entry['gained'])}"
                     f"（现可用 {len(new)} 个模型）")

    def probe_models(self, accounts: Optional[Sequence[Account]] = None,
                     *, workers: int = 4, persist: bool = True) -> Dict[str, Any]:
        """Record each account's own ``/models`` answer onto ``Account.models``.

        Returns the **union** of every catalogue seen, keyed by model id, so the
        gateway can advertise what the pool can actually serve — not what one
        arbitrary account happens to see.  Accounts that fail the probe keep
        their previous (possibly ``None``) state: a transient network error is
        not evidence that an entitlement was withdrawn.

        ``persist`` exists for out-of-process callers (the CLI): writing
        ``accounts.json`` from there would race the running gateway and could
        overwrite a session it just renewed.
        """
        rows = list(accounts if accounts is not None else self.accounts)
        rows = [a for a in rows if a.enabled and a.session_valid]
        union: Dict[str, Dict[str, Any]] = {}
        failed: List[str] = []
        stale: List[tuple] = []
        lock = threading.Lock()

        def probe(acc: Account) -> None:
            try:
                payload = self.gateway.models(acc.session, proxy=acc.proxy)
            except Exception as exc:                    # noqa: BLE001
                # ``Gateway.models`` raises for a business envelope (a dead
                # session answers 200 + code 100002).  Keep the previous
                # catalogue rather than reading the failure as "no models".
                with lock:
                    failed.append(f"{acc.name}: {exc}")
                    # Only a rejected session justifies a re-login; a timeout
                    # or upstream hiccup must not start one (a needless login
                    # is a 顶号 for whoever else is using the account).
                    status = getattr(exc, "status", 0)
                    if status in (401, 403):
                        stale.append((acc.name, status, bool(getattr(exc, "banned", False))))
                return
            raw_data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(raw_data, list):
                # No ``data`` array at all: a malformed reply, not a verdict on
                # entitlements.  Treating it as an empty catalogue wiped the
                # account and recorded a bogus downgrade — the opposite of what
                # this whole mechanism exists to prevent.
                with lock:
                    failed.append(f"{acc.name}: 响应缺少 data 列表")
                return
            data = [m for m in raw_data if isinstance(m, dict) and m.get("id")]
            if not data:
                # A well-formed but empty list is the upstream saying this
                # account may use *nothing* right now.  That is genuine data,
                # unlike a failed call, so record it: routing must not send
                # any model here, and the panel should show the account as
                # downgraded rather than healthy.
                with acc.models_lock:
                    self._note_models_locked(acc, ())
                    acc.models = ()
                    acc.models_updated_at = int(time.time())
                return
            ids = tuple(str(m["id"]) for m in data)
            with acc.models_lock:
                self._note_models_locked(acc, ids)
                acc.models = ids
                acc.models_updated_at = int(time.time())
            with lock:
                for m in data:
                    union.setdefault(str(m["id"]), m)
            # ``save`` snapshots this set under ``_lock`` while requests may be
            # writing accounts.json concurrently; mutating it under the local
            # probe lock alone allowed "Set changed size during iteration".
            with self._lock:
                self._seen_models.update(ids)

        # Keep concurrency low.  Firing all probes at once trips the upstream's
        # own throttling, which answers an empty catalogue for a handful of
        # accounts — indistinguishable from "no entitlements" and silently
        # dropping those accounts from routing.  Probing is a background task,
        # so trading a little wall-clock for trustworthy data is the right way.
        if len(rows) <= 1:
            for acc in rows:
                probe(acc)
        else:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as pool:
                list(pool.map(probe, rows))
        if rows and persist:
            self.save(force=True)
        if failed:
            self.log(f"[warn] {len(failed)} 个账号的模型列表探测失败（保留上次结果）："
                     + failed[0])
        for name, status, banned in stale:
            acc = self.get(name)
            if acc is None or acc.in_cooldown:
                continue
            if banned:
                self.mark_banned(acc, f"模型列表探测 HTTP {status}")
                continue
            # Do NOT go through ``report_failure``: that path erases the
            # session for a 401 and starts a re-login.  A catalogue probe is a
            # read that says nothing about the credentials' health — using it
            # to delete a session turned a readable account into an
            # unrecoverable one.  Bench it for the cooldown window instead, and
            # let the *routing* path re-login if a real request also fails.
            cooldown = float(self.cfg.get("cooldown_seconds") or 300)
            acc.cooldown(cooldown, "模型列表探测被拒")
            acc.last_error = f"models: HTTP {status}"
            self.log(f"账号 {acc.name} 模型列表探测被拒（HTTP {status}）"
                     f"→ 冷却 {cooldown:.0f}s（保留 session）")
        return {"models": union, "probed": len(rows) - len(failed),
                "failed": failed}

    def record_account_models(self, acc: Account, ids: Sequence[str]) -> None:
        """Record a freshly fetched catalogue for one account.

        Same bookkeeping as :meth:`probe_models` (entitlement history,
        ``acc.models``/``models_updated_at``, pool seen-model set), used by
        the panel's per-account 「获取最新模型」 button.  Caller saves the pool.
        """
        new = tuple(str(m) for m in ids)
        with acc.models_lock:
            self._note_models_locked(acc, new)
            acc.models = new
            acc.models_updated_at = int(time.time())
        with self._lock:
            self._seen_models.update(new)

    def model_stats(self) -> Dict[str, int]:
        """How many accounts are entitled to each model id."""
        counts: Dict[str, int] = {}
        for acc in self.accounts:
            if not acc.enabled or acc.banned:
                continue
            for mid in (acc.models or ()):
                counts[mid] = counts.get(mid, 0) + 1
        return counts

    def snapshot(self) -> Dict:
        return {
            "strategy": self.cfg.get("strategy"),
            "count": len(self.accounts),
            "usable": len(self.usable()),
            "models": self.model_stats(),
            "accounts": [a.public_dict() for a in self.accounts],
        }

    # --------------------------------------------------------- background

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="account-keeper",
                                        daemon=True)
        self._thread.start()
        # Catalogue probing lives on its own thread: it fans out over the whole
        # pool and must neither delay renewals nor wait for the 30-minute tick.
        if self._probe_thread is None or not self._probe_thread.is_alive():
            self._probe_thread = threading.Thread(
                target=self._model_probe_loop, name="model-probe", daemon=True)
            self._probe_thread.start()
        # Password health check on startup.  The keeper only renews sessions
        # that are *expiring*, so an account whose password was invalidated
        # upstream kept its dead password for weeks and then died at expiry.
        # Checking once at startup repairs it while the session still works.
        self._password_thread = threading.Thread(
            target=self._audit_passwords_once, name="password-audit", daemon=True)
        self._password_thread.start()
        # Short-cooldown self-healing: every 10s (configurable) probe cooled
        # accounts with a free read and lift the cooldown as soon as they
        # answer again, instead of sitting out the whole 5-minute bench.
        if self._heal_thread is None or not self._heal_thread.is_alive():
            self._heal_thread = threading.Thread(
                target=self._cooldown_heal_loop, name="cooldown-heal", daemon=True)
            self._heal_thread.start()
        if self._team_thread is None or not self._team_thread.is_alive():
            self._team_thread = threading.Thread(
                target=self._team_probe_loop, name="team-probe", daemon=True)
            self._team_thread.start()
        self.log("账号守护线程已启动（续期 + 额度刷新 + 模型权限探测 + 密码巡检 + 冷却自愈 + 团队身份探测）")

    def _audit_passwords_once(self) -> None:
        """Verify every stored password once, repairing the rejected ones.

        Repair is capped to one rotation per account per day (see
        ``_repair_password``), so restarting the gateway repeatedly cannot
        turn this into a 顶号 storm.
        """
        if not bool(self.cfg.get("auto_repair_password", True)):
            self.log("密码巡检：自动改密已关闭，跳过")
            return
        if not bool(self.cfg.get("password_audit_on_startup", True)):
            return
        targets = [a for a in self.accounts
                   if a.enabled and a.persist and a.has_password]
        if not targets:
            return
        self.log(f"密码巡检：检查 {len(targets)} 个账号的密码是否仍可用")
        repaired = failed = 0

        def check(acc: Account) -> None:
            nonlocal repaired, failed
            if acc.password_verified_at:
                return                          # proven by a real login already
            if not acc.session_valid:
                return                          # cannot rotate without a session
            if self.verify_password(acc):
                return
            if self._repair_password(acc, reason="启动密码巡检"):
                repaired += 1
            else:
                failed += 1

        with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
            list(pool.map(check, targets))
        self.save(force=True)
        self.log(f"密码巡检完成：修复 {repaired} 个，仍失败 {failed} 个")

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        interval = max(60, int(float(self.cfg.get("quota_refresh_minutes") or 30) * 60))
        while not self._stop.is_set():
            if self._stop.wait(interval):
                break
            try:
                self.tick()
            except Exception as exc:                    # noqa: BLE001
                self.log(f"账号守护线程异常：{exc}")

    def _model_probe_loop(self) -> None:
        """Re-probe catalogues on its own thread.

        Separate from :meth:`_loop` so the panel's refresh button acts within
        seconds instead of waiting for the next 30-minute maintenance pass — and
        so a slow probe cannot delay session renewal.
        """
        while not self._stop.is_set():
            # Wake often enough to honour a request promptly; the cadence
            # itself is enforced inside maybe_probe_models.
            if self._stop.wait(20):
                break
            try:
                if self.maybe_probe_models():
                    raw = self.cfg.get("model_probe_minutes")
                    self.log(f"已刷新模型权限（周期 "
                             f"{'关闭' if raw is not None and float(raw) <= 0 else f'{float(raw) if raw is not None else 60:g} 分钟'}）")
            except Exception as exc:                    # noqa: BLE001
                self.log(f"刷新模型权限失败：{exc}")

    def _team_probe_loop(self) -> None:
        """Re-probe team identity (personal vs team) on its own thread."""
        while not self._stop.is_set():
            if self._stop.wait(5):
                break
            try:
                if self.maybe_probe_team_identity():
                    raw = self.cfg.get("team_probe_minutes")
                    self.log(f"已刷新团队身份（周期 "
                             f"{'关闭' if raw is not None and float(raw) <= 0 else f'{float(raw) if raw is not None else 60:g} 分钟'}）")
            except Exception as exc:                    # noqa: BLE001
                self.log(f"刷新团队身份失败：{exc}")

    def request_team_probe(self) -> None:
        """Ask the background thread to probe team identity soon."""
        self._team_probe_requested.set()

    def maybe_probe_team_identity(self, force: bool = False) -> bool:
        raw = self.cfg.get("team_probe_minutes")
        minutes = 60.0 if raw is None else float(raw)
        requested = self._team_probe_requested.is_set()
        if minutes <= 0 and not requested and not force:
            return False
        now = time.time()
        if not force and not requested and now - self._last_team_probe < minutes * 60:
            return False
        self._team_probe_requested.clear()
        self._last_team_probe = now
        self.probe_team_identity()
        return True

    def record_team_identity(self, acc: Account, data: Dict) -> None:
        """Store the normalized ``/user/identity`` payload on the account."""
        teams = []
        for raw in (data or {}).get("teams") or []:
            if not isinstance(raw, dict):
                continue
            team_id = str(raw.get("teamId") or raw.get("team_id") or "")
            if not team_id:
                continue
            teams.append({
                "teamId": team_id,
                "name": str(raw.get("name") or ""),
                "description": str(raw.get("description") or ""),
                "status": str(raw.get("status") or ""),
                "role": str(raw.get("role") or ""),
                "joinedAt": raw.get("joinedAt") or raw.get("joined_at") or "",
            })
        current = str((data or {}).get("currentTeamId")
                      or (data or {}).get("current_team_id") or "")
        acc.team_identity = {
            "currentTeamId": current,
            "isInternal": bool((data or {}).get("isInternal")),
            "teams": teams,
        }
        acc.team_checked_at = int(time.time())
        acc.team_error = ""
        if not current:
            acc.team_balance = {}

    def probe_team_identity(self, accounts: Optional[Sequence[Account]] = None) -> int:
        """Probe ``/user/identity`` for accounts (background/on-demand)."""
        targets = [a for a in (accounts or self.accounts)
                   if a.enabled and not a.banned and a.session and a.session_valid]
        if not targets:
            return 0

        def probe(acc: Account) -> bool:
            try:
                data = self.gateway.user_identity(acc.session, proxy=acc.proxy)
            except Exception as exc:                    # noqa: BLE001
                acc.team_error = str(exc)[:200]
                return False
            self.record_team_identity(acc, data)
            return True

        with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
            ok = sum(1 for done in pool.map(probe, targets) if done)
        if ok:
            self.save(force=True)
        return ok

    def _cooldown_heal_loop(self) -> None:
        """Short-cooldown self-healing probe (default: every 10 seconds)."""
        while not self._stop.is_set():
            raw = self.cfg.get("cooldown_heal_seconds")
            seconds = 10.0 if raw is None else float(raw)
            if seconds <= 0:
                return
            if self._stop.wait(max(1.0, seconds)):
                break
            try:
                self.heal_cooled_accounts()
            except Exception as exc:                    # noqa: BLE001
                self.log(f"冷却自愈探测异常：{exc}")

    def heal_cooled_accounts(self) -> int:
        """Probe short-cooldown accounts once and lift those that healed.

        A cooldown from a transient failure is a 5-minute bench, but the
        upstream often accepts the account again within seconds.  Every
        ``cooldown_heal_seconds`` (default 10s) this runs one **free**,
        authenticated quota read per short-cooldown account and clears the
        cooldown on success, so a recovered account re-enters routing without
        waiting out the whole window.  Quota cooldowns (until next midnight)
        and 429 rate-limit cooldowns are left alone: a free quota read cannot
        tell whether the model service has stopped throttling the account, and
        clearing it early just makes the next request hit 429 again.
        """
        targets = [a for a in list(self.accounts)
                   if a.enabled and not a.banned and a.in_cooldown
                   and a.cooldown_reason not in ("quota", "rate_limit")
                   and a.session]
        if not targets:
            return 0

        def probe(acc: Account) -> bool:
            try:
                quota = self.gateway.quota(acc.session, proxy=acc.proxy)
            except UpstreamError as exc:
                if (exc.status == 401 and acc.has_password
                        and not self._login_blocked(acc)):
                    # session rejected: try the normal background relogin,
                    # at most once a minute per account so a network failure
                    # cannot turn this into a login loop.
                    last = self._heal_recovery_at.get(acc.name, 0.0)
                    if time.time() - last >= 60.0:
                        self._heal_recovery_at[acc.name] = time.time()
                        self.schedule_recovery(acc)
                return False
            except Exception:                        # noqa: BLE001
                return False
            acc.balance = quota.get("balance")
            acc.daily_balance = quota.get("daily_balance")
            acc.available = quota.get("available")
            if quota.get("ledger_total") is not None:
                acc.ledger_total = int(quota["ledger_total"])
            acc.quota_updated_at = int(time.time())
            acc.quota_checked_at = acc.quota_updated_at
            acc.quota_auth_faults = 0
            acc.clear_cooldown()
            acc.last_error = ""
            self.log(f"账号 {acc.name} 冷却自愈（读取成功），已提前解除冷却")
            return True

        with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
            healed = sum(1 for ok in pool.map(probe, targets) if ok)
        if healed:
            self.save(force=True)
        return healed

    def _maintain(self, acc: Account, upgrade_days: float) -> None:
        try:
            if (upgrade_days > 0 and self.auto_set_password()
                    and not acc.has_password and acc.session_valid
                    and acc.days_left is not None
                    and acc.days_left <= upgrade_days):
                self.ensure_password(acc)
            self.ensure_session(acc)
            self.refresh_quota(acc)
        except (AccountError, PoolError) as exc:
            self.log(f"账号 {acc.name} 维护失败：{exc}")
        except Exception as exc:                        # noqa: BLE001
            self.log(f"账号 {acc.name} 维护异常：{exc}")

    def tick(self) -> None:
        """One maintenance pass: renew sessions, refresh quota.

        Password-less accounts are upgraded shortly before their session
        expires (``password_set_before_days``) so they never fall back to
        needing a human-read SMS code.

        Accounts are independent and each step is a network round-trip, so
        they run concurrently; a pool of N accounts used to take N times the
        per-account latency (minutes on a phone).
        """
        upgrade_days = float(self.cfg.get("password_set_before_days")
                             if self.cfg.get("password_set_before_days") is not None
                             else 1)
        targets = [a for a in self.accounts if a.enabled]
        if not targets:
            return
        with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
            list(pool.map(lambda a: self._maintain(a, upgrade_days), targets))
        self.save()

    def request_model_probe(self) -> None:
        """Ask the keeper to probe soon (panel "refresh" button).

        Probes are network fan-out over the whole pool, so they must not run on
        a request thread: a panel click used to block for minutes on a phone
        link and bench accounts whose sessions were rejected along the way.
        """
        self._probe_requested.set()

    def maybe_probe_models(self, force: bool = False) -> bool:
        """Probe catalogues on a slow cadence while the keeper runs.

        Entitlements come and go without any traffic (the upstream re-scopes
        accounts on its own schedule), and ``accounts.json`` would otherwise
        keep the list captured at the last startup — so a recovered account
        never comes back and a newly downgraded one keeps taking paid traffic.
        Returns True when a probe ran.
        """
        raw = self.cfg.get("model_probe_minutes")
        minutes = 60.0 if raw is None else float(raw)
        requested = self._probe_requested.is_set()
        if minutes <= 0 and not requested:
            return False                       # explicitly disabled
        now = time.time()
        if not requested and now - self._last_model_probe < minutes * 60:
            return False
        self._probe_requested.clear()
        self._last_model_probe = now
        self.probe_models()
        return True

    def bootstrap(self) -> None:
        """Login/Fill any account that has no usable session.

        Concurrent for the same reason as :meth:`tick`: expired sessions in a
        large pool would otherwise be re-logged in one by one.
        """
        targets = [a for a in self.accounts
                   if a.enabled and not a.session_valid]
        if not targets:
            return

        def login(acc: Account) -> None:
            try:
                self.ensure_session(acc)
            except Exception as exc:                    # noqa: BLE001
                self.log(f"账号 {acc.name} 启动登录失败：{exc}")

        with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
            list(pool.map(login, targets))
        self.save()
