import io
import json
import os
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir, closing
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch

from agent.api import API
from agent.config import Profile, load_profile
from agent.demo import DemoProvider
from agent.observability import LOG_PATH
from agent.providers import ProviderFailure
from agent.sdk import AgentService, Grant, Quota, ServiceError
from agent.storage import profile_path


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root / "default")))
        self.clients = {
            "first-credential": Grant("a", "user1", frozenset({"math"})),
            "second-credential": Grant("b", "user2", frozenset({"math"})),
        }
        self.service = self.enterContext(
            AgentService(
                self.root,
                authenticate=self.clients.get,
                profiles={"math": load_profile(), "blocked": load_profile()},
                quotas={t: Quota(3, 20, 20, 60000) for t in ("a", "b")},
            )
        )
        self.api = API(self.service)

    def test_access_control_idempotence_and_audit(self) -> None:
        for credential, name in [("wrong", "math"), ("first-credential", "blocked")]:
            with self.assertRaises(ServiceError):
                self.service.run(credential, name, "x")
        for rid in ("../bad", "sk-synthetic000", ""):
            with self.assertRaises(ServiceError):
                self.service.run("first-credential", "math", "x", request_id=rid)
        result = self.service.run("first-credential", "math", "679*54", request_id="r1")
        self.assertEqual(result.result.answer, "36666")
        with self.assertRaisesRegex(ServiceError, "duplicate_request"):
            self.service.run("first-credential", "math", "changed", request_id="r1")
        self.service.run("second-credential", "math", "4+2", request_id="r1")
        usage = self.service.usage("first-credential")
        self.assertEqual((usage["requests"], usage["steps"], usage["calls"]), (1, 2, 1))
        database = self.service.root / "audit.sqlite3"
        self.assertEqual(S_IMODE(database.stat().st_mode), 0o600)
        with closing(sqlite3.connect(database)) as db:
            records = str(db.execute("select * from tasks").fetchall()) + LOG_PATH.read_text()
        for marker in ("credential", "679*54", "36666"):
            self.assertNotIn(marker, records)
        self.clients.clear()
        with self.assertRaises(ServiceError):
            self.service.usage("first-credential")

    def test_concurrent_isolation_and_duplicate_protection(self) -> None:
        barrier = Barrier(2)

        def factory(profile: Profile) -> DemoProvider:
            folder = profile_path(profile.profile_id)
            barrier.wait(timeout=3)
            (folder / "seen").write_text("marker")
            return DemoProvider()

        self.service.executor = factory
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(lambda k: self.service.run(k, "math", "4+2"), self.clients))
        self.assertEqual([r.result.status for r in rows], ["ok", "ok"])
        for tenant in ("a", "b"):
            self.assertTrue(
                (self.service.root / "tenants" / tenant / "math/profiles/default/seen").exists()
            )
        self.assertFalse((self.root / "default").exists())
        self.service.executor = lambda _: DemoProvider()

        def invoke(key: str) -> str:
            try:
                return self.service.run(key, "math", "4+2", request_id="duplicate").result.status
            except ServiceError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(
                sorted(pool.map(invoke, ["first-credential"] * 2)), ["duplicate_request", "ok"]
            )

    def test_crash_after_dispatch_does_not_replay_or_free_reserved_quota(self) -> None:
        client = Mock()
        client.complete.side_effect = SystemExit(1)
        self.service.executor = lambda _: client
        with self.assertRaises(SystemExit):
            self.service.run("first-credential", "math", "4+2", request_id="uncertain")
        with AgentService(
            self.root,
            authenticate=self.clients.get,
            profiles={"math": load_profile()},
            quotas={"a": Quota(3, 20, 20, 60000, parallel=1)},
        ) as restarted:
            self.assertEqual(restarted.usage("first-credential")["running"], 1)
            with self.assertRaisesRegex(ServiceError, "duplicate_request"):
                restarted.run("first-credential", "math", "4+2", request_id="uncertain")
            with self.assertRaisesRegex(ServiceError, "quota_exceeded"):
                restarted.run("first-credential", "math", "4+2", request_id="new")
        client.complete.assert_called_once()

    def test_daily_limit_survives_reopen(self) -> None:
        for _ in range(3):
            self.service.run("first-credential", "math", "hi")
        with AgentService(
            self.root,
            authenticate=self.clients.get,
            profiles={"math": load_profile()},
            quotas={"a": Quota(3, 20, 20, 60000)},
        ) as other:
            with self.assertRaisesRegex(ServiceError, "quota_exceeded"):
                other.run("first-credential", "math", "hi")

    def test_provider_failure_is_sanitized_and_charged(self) -> None:
        provider = Mock()
        provider.complete.side_effect = ProviderFailure("private-provider-data")
        self.service.executor = lambda _: provider
        result = self.service.run("first-credential", "math", "hi")
        self.assertEqual(result.result.status, "error")
        self.assertNotIn("private-provider-data", LOG_PATH.read_text())
        self.assertNotIn(
            b"private-provider-data", (self.service.root / "audit.sqlite3").read_bytes()
        )
        self.assertEqual(self.service.usage("first-credential")["failed"], 1)
        self.assertGreater(self.service.usage("first-credential")["tokens"], 0)

    def test_invalid_response_preserves_measured_usage_in_result_and_sdk(self) -> None:
        provider = Mock()
        provider.complete.side_effect = ProviderFailure(
            "invalid_response",
            usage={"prompt_tokens": 300, "completion_tokens": 85, "total_tokens": 385},
        )
        self.service.executor = lambda _: provider
        receipt = self.service.run("first-credential", "math", "hi")
        self.assertEqual(receipt.result.status, "invalid_response")
        self.assertEqual(receipt.result.tool_calls, 0)
        self.assertEqual(receipt.result.usage["total_tokens"], 385)
        self.assertEqual(self.service.usage("first-credential")["tokens"], 385)

    def test_parallel_quota_persists_across_utc_midnight_and_reconciles(self) -> None:
        from threading import Event, Thread

        started = Event()
        release = Event()

        class SlowProvider:
            def complete(self, request: object, *, timeout: float) -> object:
                from agent.providers import Answer, ModelResponse

                started.set()
                release.wait(5)
                return ModelResponse(Answer("done"))

        with (
            patch("agent.sdk._day", return_value="2026-12-27") as mocked_day,
            AgentService(
                self.root / "midnight",
                authenticate=self.clients.get,
                profiles={"math": load_profile()},
                quotas={"a": Quota(10, 40, 20, 60000, parallel=1)},
                executor=lambda _: SlowProvider(),  # type: ignore[arg-type,return-value]
            ) as svc,
        ):
            done: list[str] = []

            def worker() -> None:
                done.append(
                    svc.run("first-credential", "math", "hi", request_id="day1").result.status
                )

            thread = Thread(target=worker)
            thread.start()
            self.assertTrue(started.wait(5))
            # Midnight UTC rolls over while day1 is still running.
            mocked_day.return_value = "2026-12-28"
            self.assertEqual(svc.usage("first-credential")["running"], 1)
            with self.assertRaisesRegex(ServiceError, "quota_exceeded"):
                svc.run("first-credential", "math", "hi", request_id="day2")
            release.set()
            thread.join(5)
            self.assertEqual(done, ["ok"])
            self.assertEqual(svc.usage("first-credential")["running"], 0)
            self.assertEqual(
                svc.run("first-credential", "math", "hi", request_id="day2").result.status, "ok"
            )
            # Reconcile frees a crashed running slot while keeping duplicate_request protection.
            with svc._db() as db:
                db.execute(
                    "INSERT INTO tasks VALUES "
                    "('a','stuck','user-a','math','2026-12-27','running',1,0,10,0)"
                )
            with self.assertRaisesRegex(ServiceError, "quota_exceeded"):
                svc.run("first-credential", "math", "hi", request_id="day2b")
            self.assertTrue(svc.reconcile("a", "stuck", "aborted"))
            self.assertFalse(svc.reconcile("a", "stuck", "aborted"))
            with self.assertRaisesRegex(ServiceError, "duplicate_request"):
                svc.run("first-credential", "math", "hi", request_id="stuck")
            self.assertEqual(
                svc.run("first-credential", "math", "hi", request_id="day2b").result.status, "ok"
            )

    def test_reserve_negative_calls_and_reconcile_race_and_pre_dispatch_interrupt(self) -> None:
        from threading import Event, Thread

        # 1. Quota calls lowered below already-used calls must reject cleanly without zombie row.
        self.service.run("first-credential", "math", "2+3", request_id="c1")
        self.service.run("first-credential", "math", "3+4", request_id="c2")
        self.service.quotas["a"] = Quota(10, 40, 1, 60000, parallel=2)
        with self.assertRaisesRegex(ServiceError, "quota_exceeded"):
            self.service.run("first-credential", "math", "hi", request_id="c3")
        usage = self.service.usage("first-credential")
        self.assertEqual((usage["running"], usage["calls"]), (0, 2))
        self.service.quotas["a"] = Quota(10, 40, 20, 60000, parallel=2)

        # 2. Pre-dispatch KeyboardInterrupt in executor releases running slot as cancelled.
        def interrupting(_: Profile) -> DemoProvider:
            raise KeyboardInterrupt

        self.service.executor = interrupting
        receipt = self.service.run("first-credential", "math", "hi", request_id="pre-int")
        self.assertEqual(receipt.result.status, "cancelled")
        self.assertEqual(self.service.usage("first-credential")["running"], 0)

        # 3. Reconciling an in-flight task must not be overwritten when the worker finishes.
        started = Event()
        release = Event()

        from agent.providers import Answer, ModelResponse, Request

        class Slow:
            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                started.set()
                release.wait(5)
                return ModelResponse(Answer("late"), {"total_tokens": 77})

        self.service.executor = lambda _: Slow()
        worker = Thread(
            target=lambda: self.service.run("first-credential", "math", "hi", request_id="inflight")
        )
        worker.start()
        self.assertTrue(started.wait(5))
        self.assertTrue(self.service.reconcile("a", "inflight", "aborted"))
        release.set()
        worker.join(5)
        with self.service._db() as db:
            row = db.execute(
                "SELECT status, tokens FROM tasks WHERE tenant='a' AND request_id='inflight'"
            ).fetchone()
            mode = db.execute("PRAGMA journal_mode").fetchone()[0]
            daily = db.execute(
                "SELECT requests, tokens FROM daily_usage WHERE tenant='a'"
            ).fetchone()
        self.assertEqual(row, ("aborted", 77))
        self.assertEqual(mode.lower(), "wal")
        self.assertGreaterEqual(daily[0], 3)

        # Backfill migration: pre-existing tasks DB without daily_usage populates counters cleanly.
        legacy_root = self.root / "legacy"
        legacy_svc = legacy_root / "agent-service"
        legacy_svc.mkdir(parents=True, mode=0o700)
        legacy_db = legacy_svc / "audit.sqlite3"
        with closing(sqlite3.connect(legacy_db)) as db:
            db.execute("""CREATE TABLE tasks (
                tenant TEXT, request_id TEXT, subject TEXT, profile TEXT, day TEXT,
                status TEXT, steps INTEGER, calls INTEGER, tokens INTEGER, duration_ms INTEGER,
                PRIMARY KEY (tenant,request_id))""")
            db.execute(
                "INSERT INTO tasks VALUES ('a','old1','u','math','2026-12-27','ok',2,1,500,10)"
            )
            db.commit()
        os.chmod(legacy_db, 0o600)
        with (
            patch("agent.sdk._day", return_value="2026-12-27"),
            AgentService(
                legacy_root,
                authenticate=self.clients.get,
                profiles={"math": load_profile()},
                quotas={"a": Quota(10, 40, 20, 60000)},
            ) as migrated,
        ):
            self.assertEqual(migrated.usage("first-credential")["tokens"], 500)
            self.assertEqual(migrated.usage("first-credential")["requests"], 1)

    def test_wsgi_contract(self) -> None:
        payload = {"profile": "math", "request_id": "new", "question": "4+2"}

        def request(
            body: dict[str, str], key: str = "first-credential", usage: bool = False
        ) -> tuple[int, str]:
            raw = json.dumps(body).encode()
            start = Mock()
            env = {
                "PATH_INFO": "/v1/usage" if usage else "/v1/tasks",
                "REQUEST_METHOD": "GET" if usage else "POST",
                "HTTP_AUTHORIZATION": "Bearer " + key,
                "CONTENT_LENGTH": str(len(raw)),
                "CONTENT_TYPE": "application/json",
                "wsgi.input": io.BytesIO(raw),
            }
            data = b"".join(self.api(env, start))
            return int(start.call_args.args[0][:3]), data.decode()

        self.assertEqual(request(payload, "bad")[0], 401)
        self.assertEqual(request({**payload, "tenant": "b"})[0], 400)
        code, data = request(payload)
        self.assertEqual((code, json.loads(data)["result"]["answer"]), (200, "6"))
        self.assertEqual(request(payload)[0], 409)
        self.assertEqual(json.loads(request({}, usage=True)[1])["usage"]["requests"], 1)

        # Pre-auth checks must run before reading wsgi.input or revealing routes.
        unread = Mock()
        unread.read.side_effect = AssertionError("wsgi.input must not be read before auth")
        for auth_header, path in (
            ("Bearer ", "/v1/tasks"),
            ("Bearer bad", "/v1/tasks"),
            ("Bearer bad", "/v1/nonexistent"),
        ):
            start = Mock()
            self.api(
                {
                    "PATH_INFO": path,
                    "REQUEST_METHOD": "POST",
                    "HTTP_AUTHORIZATION": auth_header,
                    "CONTENT_LENGTH": "10",
                    "CONTENT_TYPE": "application/json",
                    "wsgi.input": unread,
                },
                start,
            )
            self.assertEqual(int(start.call_args.args[0][:3]), 401)
        unread.read.assert_not_called()

        # RFC-strict Content-Length, Transfer-Encoding, Content-Type, and lone surrogates.
        ok_body = json.dumps({"profile": "math", "request_id": "ok-ct", "question": "1+1"}).encode()
        start = Mock()
        self.api(
            {
                "PATH_INFO": "/v1/tasks",
                "REQUEST_METHOD": "POST",
                "HTTP_AUTHORIZATION": "Bearer first-credential",
                "CONTENT_LENGTH": str(len(ok_body)),
                "CONTENT_TYPE": "Application/JSON; charset=utf-8",
                "wsgi.input": io.BytesIO(ok_body),
            },
            start,
        )
        self.assertEqual(int(start.call_args.args[0][:3]), 200)
        for bad_env in (
            {"CONTENT_LENGTH": "1_0", "CONTENT_TYPE": "application/json"},
            {"CONTENT_LENGTH": "+10", "CONTENT_TYPE": "application/json"},
            {"CONTENT_LENGTH": "10", "CONTENT_TYPE": None},
            {
                "CONTENT_LENGTH": str(len(ok_body)),
                "CONTENT_TYPE": "application/json",
                "HTTP_TRANSFER_ENCODING": "",
            },
        ):
            start = Mock()
            self.api(
                {
                    "PATH_INFO": "/v1/tasks",
                    "REQUEST_METHOD": "POST",
                    "HTTP_AUTHORIZATION": "Bearer first-credential",
                    "wsgi.input": io.BytesIO(ok_body),
                    **bad_env,
                },
                start,
            )
            self.assertEqual(int(start.call_args.args[0][:3]), 400)
        surrogate = b'{"profile":"math","request_id":"surr","question":"\\ud800"}'
        start = Mock()
        self.api(
            {
                "PATH_INFO": "/v1/tasks",
                "REQUEST_METHOD": "POST",
                "HTTP_AUTHORIZATION": "Bearer first-credential",
                "CONTENT_LENGTH": str(len(surrogate)),
                "CONTENT_TYPE": "application/json",
                "wsgi.input": io.BytesIO(surrogate),
            },
            start,
        )
        self.assertEqual(int(start.call_args.args[0][:3]), 400)
