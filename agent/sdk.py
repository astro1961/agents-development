"""Versioned, one-shot agent service. The host authenticates and selects trusted profiles."""

import os
import re
import sqlite3
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from uuid import uuid4

from .budget import Budget
from .capabilities import Factory
from .config import Profile
from .core import Result, run_task
from .observability import LOG, logging_session
from .providers import Provider, ProviderFailure
from .runtime import open_session, provider_for
from .storage import SECRET, isolated_home, private_dir

VERSION = 1
_ID = re.compile("[a-zA-Z0-9_-]{1,64}")


class ServiceError(Exception):
    """Public status without untrusted input or implementation details."""


@dataclass(frozen=True)
class Grant:
    tenant: str
    subject: str
    profiles: frozenset[str]

    def __post_init__(self) -> None:
        if not all(
            _ID.fullmatch(k) and not SECRET.search(k)
            for k in (self.tenant, self.subject, *self.profiles)
        ):
            raise ValueError("Expected opaque IDs")


@dataclass(frozen=True)
class Quota:
    requests: int
    steps: int
    calls: int
    tokens: int
    parallel: int = 2

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or v < 1
            for v in (self.requests, self.steps, self.tokens, self.parallel)
        ) or (type(self.calls) is not int or self.calls < 0):
            raise ValueError("Invalid quota")


@dataclass(frozen=True)
class Receipt:
    request_id: str
    result: Result
    version: int = VERSION


def _day() -> str:
    return datetime.now(UTC).date().isoformat()


def _running(db: sqlite3.Connection, tenant: str) -> int:
    row = db.execute(
        "SELECT count(*) FROM tasks WHERE tenant=? AND status='running'",
        (tenant,),
    ).fetchone()
    return int(row[0]) if row else 0


def _usage(db: sqlite3.Connection, tenant: str, day: str) -> dict[str, int]:
    row = db.execute(
        "SELECT requests, steps, calls, tokens, failed FROM daily_usage WHERE tenant=? AND day=?",
        (tenant, day),
    ).fetchone()
    requests, steps, calls, tokens, failed = row if row else (0, 0, 0, 0, 0)
    return {
        "requests": requests,
        "steps": steps,
        "calls": calls,
        "tokens": tokens,
        "running": _running(db, tenant),
        "failed": failed,
    }


class AgentService:
    def __init__(
        self,
        root: Path,
        *,
        authenticate: Callable[[str], Grant | None],
        profiles: Mapping[str, Profile],
        quotas: Mapping[str, Quota],
        capabilities: Mapping[str, Factory] | None = None,
        executor: Callable[[Profile], Provider] = provider_for,
    ) -> None:
        self.root = root / "agent-service"
        self.authenticate = authenticate
        self.profiles = dict(profiles)
        self.quotas = dict(quotas)
        self.capabilities = dict(capabilities or {})
        self.executor = executor
        self._stack: ExitStack | None = None

    def __enter__(self) -> "AgentService":
        if self._stack is not None:
            raise RuntimeError("Already running")
        with ExitStack() as stack:
            stack.enter_context(logging_session(json_mode=True))
            private_dir(self.root)
            private_dir(self.root / "tenants")
            self._prepare_db()
            with self._db() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                    tenant TEXT, request_id TEXT, subject TEXT, profile TEXT, day TEXT,
                    status TEXT, steps INTEGER, calls INTEGER, tokens INTEGER, duration_ms INTEGER,
                    PRIMARY KEY (tenant,request_id))""")
                db.execute("CREATE INDEX IF NOT EXISTS daily ON tasks(tenant,day)")
                db.execute("CREATE INDEX IF NOT EXISTS active_tasks ON tasks(tenant,status)")
                db.execute("""CREATE TABLE IF NOT EXISTS daily_usage (
                    tenant TEXT NOT NULL, day TEXT NOT NULL,
                    requests INTEGER NOT NULL, steps INTEGER NOT NULL, calls INTEGER NOT NULL,
                    tokens INTEGER NOT NULL, failed INTEGER NOT NULL,
                    PRIMARY KEY (tenant, day))""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS tasks_ai AFTER INSERT ON tasks BEGIN
                    INSERT INTO daily_usage (tenant, day, requests, steps, calls, tokens, failed)
                    VALUES (
                        NEW.tenant, NEW.day, 1, NEW.steps, NEW.calls, NEW.tokens,
                        CASE WHEN NEW.status NOT IN ('running','ok') THEN 1 ELSE 0 END
                    )
                    ON CONFLICT(tenant, day) DO UPDATE SET
                        requests = requests + 1,
                        steps = steps + excluded.steps,
                        calls = calls + excluded.calls,
                        tokens = tokens + excluded.tokens,
                        failed = failed + excluded.failed;
                END""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS tasks_au AFTER UPDATE ON tasks BEGIN
                    UPDATE daily_usage SET
                        steps = steps + (NEW.steps - OLD.steps),
                        calls = calls + (NEW.calls - OLD.calls),
                        tokens = tokens + (NEW.tokens - OLD.tokens),
                        failed = failed
                            + (CASE WHEN NEW.status NOT IN ('running','ok') THEN 1 ELSE 0 END)
                            - (CASE WHEN OLD.status NOT IN ('running','ok') THEN 1 ELSE 0 END)
                    WHERE tenant = NEW.tenant AND day = NEW.day;
                END""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS tasks_ad AFTER DELETE ON tasks BEGIN
                    UPDATE daily_usage SET
                        requests = requests - 1,
                        steps = steps - OLD.steps,
                        calls = calls - OLD.calls,
                        tokens = tokens - OLD.tokens,
                        failed = failed
                            - (CASE WHEN OLD.status NOT IN ('running','ok') THEN 1 ELSE 0 END)
                    WHERE tenant = OLD.tenant AND day = OLD.day;
                END""")
                # Backfill daily_usage once if opening a pre-existing database without counters.
                if (
                    db.execute("SELECT 1 FROM daily_usage LIMIT 1").fetchone() is None
                    and db.execute("SELECT 1 FROM tasks LIMIT 1").fetchone() is not None
                ):
                    db.execute("""INSERT INTO daily_usage
                        SELECT tenant, day, count(*), coalesce(sum(steps),0),
                               coalesce(sum(calls),0), coalesce(sum(tokens),0),
                               coalesce(sum(status NOT IN ('running','ok')),0)
                        FROM tasks GROUP BY tenant, day""")
            LOG.info("service_started", extra={"rows": len(self.profiles)})
            self._stack = stack.pop_all()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._stack:
            LOG.info("service_stopped")
            self._stack.close()
            self._stack = None

    def _prepare_db(self) -> None:
        path = self.root / "audit.sqlite3"
        fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ServiceError("storage_error")
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        path = self.root / "audit.sqlite3"
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ServiceError("storage_error")
        with closing(sqlite3.connect(path, timeout=5)) as db, db:
            yield db

    def _grant(self, credential: str) -> Grant:
        if self._stack is None:
            raise ServiceError("unavailable")
        try:
            principal = self.authenticate(credential) if credential else None
        except Exception:
            LOG.warning("auth_failed")
            raise ServiceError("unauthorized") from None
        if not isinstance(principal, Grant) or principal.tenant not in self.quotas:
            LOG.warning("auth_denied")
            raise ServiceError("unauthorized")
        return principal

    def verify(self, credential: str) -> Grant:
        return self._grant(credential)

    def usage(self, credential: str) -> dict[str, int]:
        user = self._grant(credential)
        with self._db() as db:
            return _usage(db, user.tenant, _day())

    def reconcile(self, tenant: str, request_id: str, status: str = "reconciled") -> bool:
        if self._stack is None:
            raise ServiceError("unavailable")
        if (
            not _ID.fullmatch(tenant)
            or not _ID.fullmatch(request_id)
            or not _ID.fullmatch(status)
            or status == "running"
        ):
            raise ServiceError("bad_request")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            cur = db.execute(
                "UPDATE tasks SET status=? WHERE tenant=? AND request_id=? AND status='running'",
                (status, tenant, request_id),
            )
            changed = cur.rowcount > 0
        if changed:
            LOG.info("service_task_reconciled")
        return changed

    def _reserve(self, user: Grant, name: str, rid: str) -> Budget:
        quota = self.quotas[user.tenant]
        limits = self.profiles[name].limits
        day = _day()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM tasks WHERE tenant=? AND request_id=?", (user.tenant, rid)
            ).fetchone():
                raise ServiceError("duplicate_request")
            used = _usage(db, user.tenant, day)
            remaining = quota.tokens - used["tokens"]
            steps = min(quota.steps - used["steps"], limits.max_steps)
            calls = min(quota.calls - used["calls"], limits.max_tool_calls)
            if (
                used["requests"] >= quota.requests
                or remaining < 1
                or steps < 1
                or calls < 0
                or used["running"] >= quota.parallel
            ):
                raise ServiceError("quota_exceeded")
            per_task = limits.max_total_tokens or max(1, quota.tokens // quota.parallel)
            tokens = min(remaining, per_task)
            budget = Budget(steps, calls, tokens=tokens)
            db.execute(
                "INSERT INTO tasks VALUES (?,?,?,?,?,'running',?,?,?,0)",
                (user.tenant, rid, user.subject, name, day, steps, calls, tokens),
            )
        return budget

    def run(
        self, credential: str, profile: str, question: str, *, request_id: str | None = None
    ) -> Receipt:
        user = self._grant(credential)
        if profile not in user.profiles or profile not in self.profiles:
            LOG.warning("access_denied")
            raise ServiceError("forbidden")
        rid = request_id if request_id is not None else uuid4().hex
        if (
            not _ID.fullmatch(rid)
            or SECRET.search(rid)
            or rid == credential
            or not question.strip()
            or len(question) > 64000
        ):
            raise ServiceError("bad_request")
        try:
            budget = self._reserve(user, profile, rid)
        except ServiceError as exc:
            LOG.warning("reservation_denied", extra={"status": str(exc)})
            raise
        steps, calls = budget.steps, budget.calls
        settings = self.profiles[profile]
        LOG.info("service_task_started")
        dispatched = False
        try:
            tenant = private_dir(private_dir(self.root / "tenants") / user.tenant)
            home = private_dir(tenant / profile)
            with (
                isolated_home(home),
                open_session(settings, capabilities=self.capabilities) as session,
            ):
                provider = self.executor(settings)
                dispatched = True
                result = run_task(question, session, provider, budget=budget)
        except KeyboardInterrupt:
            if dispatched:
                raise
            result = Result("cancelled", None, 0, 0, 0)
        except ProviderFailure:
            result = Result("provider_error", None, 0, 0, 0)
        except Exception:
            LOG.error("service_task_failed")
            result = Result("service_error", None, 0, 0, 0)
        with self._db() as db:
            db.execute(
                """UPDATE tasks
                   SET status=CASE WHEN status='running' THEN ? ELSE status END,
                       steps=?,calls=?,tokens=?,duration_ms=?
                   WHERE tenant=? AND request_id=?""",
                (
                    result.status,
                    steps - budget.steps,
                    calls - budget.calls,
                    budget.charged,
                    result.duration_ms,
                    user.tenant,
                    rid,
                ),
            )
        LOG.info(
            "service_task_finished",
            extra={
                "steps": result.steps,
                "tool_calls": result.tool_calls,
                "duration_ms": result.duration_ms,
            },
        )
        return Receipt(rid, result)
