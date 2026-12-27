import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import Profile, load_profile
from agent.core import run_task
from agent.providers import Answer, ModelResponse, ProviderFailure
from agent.routing import Router, choose
from agent.runtime import open_session
from agent.study import Study


class RoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.home)))
        self.profile = load_profile()

    def test_measurements_and_remaining_budget(self) -> None:
        path = self.home / "scores.json"
        row = {"complexity": "short", "passed": False, "steps": 1, "duration_ms": 1}
        strong = {**row, "passed": True, "steps": 6, "duration_ms": 50}
        path.write_text(
            json.dumps({"results": {"direct": {"runs": [row]}, "vote": {"runs": [strong]}}})
        )
        self.assertEqual(choose(path, "question", 8), "vote")
        self.assertEqual(choose(path, "question", 2), "direct")
        self.assertEqual(choose(path, "x" * 3000, 8), "direct")
        from agent.routing import complexity

        self.assertEqual(complexity("Составь план."), "compound")
        self.assertEqual(complexity("Нужен план?"), "compound")
        # Router cache key must isolate require and skip web profiles.
        study_cache = Study([self.profile], Budget(6, 4))
        router_c = Router(study_cache, (" 5 ",), None, True)
        self.assertEqual(router_c.run(" 2+3 ", "direct").answer, "5")
        self.assertEqual(router_c.run("2+3", "direct").stages, [])
        router_c.require = ("99",)
        self.assertEqual(router_c.run("2+3", "direct").status, "verification_failed")

    def test_routing_fallback_and_cache_are_scoped(self) -> None:
        weak = Mock()
        weak.complete.return_value = ModelResponse(Answer("unverified"))
        strong = Mock()
        strong.complete.return_value = ModelResponse(Answer("confirmed"))

        def client(profile: Profile) -> Mock:
            return weak if profile.profile_id == "default" else strong

        study = Study([self.profile], Budget(2, 1), executor=client)
        router = Router(study, ("confirmed",), replace(self.profile, profile_id="strong"), True)
        result = router.run("q", "direct")
        self.assertEqual(result.answer, "confirmed")
        self.assertEqual(len(result.stages), 2)
        self.assertEqual(router.run("q", "direct").stages, [])
        self.assertEqual(router.run("another", "direct").status, "budget_limit")
        weak.complete.assert_called_once()
        strong.complete.assert_called_once()

    def test_estimate_reservation_and_settlement(self) -> None:
        budget = Budget(3, 2, tokens=2000)
        with open_session(self.profile) as session:
            request = session.request("2+2")
            req, reserved = budget.model(request)
            self.assertLess(req.model.max_tokens, request.model.max_tokens)
            with self.assertRaises(ProviderFailure):
                budget.model(request)
            budget.settle(reserved, {"prompt_tokens": 35, "completion_tokens": 10})
            self.assertEqual(budget.charged, 45)
            budget.model(request)
            self.assertEqual(budget.charged, 2000)

    def test_quota_failure_blocks_queued_model_and_tool_calls(self) -> None:
        client = Mock()
        client.complete.side_effect = ProviderFailure("rate_limit")
        budget = Budget(5, 4)
        study = Study([self.profile], budget, workers=1, executor=lambda profile: client)
        result = study.run("test", "vote")
        self.assertEqual(result.status, "rate_limit")
        self.assertEqual(result.metrics()["steps"], 1)
        client.complete.assert_called_once()
        with self.assertRaises(ProviderFailure):
            budget.reserve_tool()
        self.assertEqual(budget.calls, 4)

    def test_token_cap_before_network_and_across_steps(self) -> None:
        profile = replace(self.profile, limits=replace(self.profile.limits, max_total_tokens=1))
        client = Mock()
        with open_session(profile) as session:
            result = run_task("q", session, client)
            self.assertEqual((result.status, result.steps), ("budget_limit", 0))
            client.complete.assert_not_called()

    def test_shared_budget_not_poisoned_and_require_history_raises_budget_limit(self) -> None:
        # 1. Tight per-profile max_total_tokens must not permanently clamp shared Budget.token_cap.
        profile = replace(self.profile, limits=replace(self.profile.limits, max_total_tokens=3000))
        shared = Budget(10, 4, tokens=50000)
        client = Mock()
        client.complete.return_value = ModelResponse(Answer("ok"), {"total_tokens": 2500})
        outcome = Study([profile], shared, workers=1, executor=lambda _: client).run("2+2", "vote")
        self.assertEqual(outcome.status, "ok")
        self.assertEqual(shared.token_cap, 50000)
        self.assertEqual(shared.charged, 7500)

        # 2. Token exhaustion with require_history=True raises budget_limit, not context_limit.
        from agent.providers import Request, Turn

        tight = Budget(2, 0, tokens=10)
        req = Request("sys", (Turn("old", "ans"),), "q", (), (), require_history=True)
        with self.assertRaises(ProviderFailure) as err:
            tight.model(req)
        self.assertEqual(err.exception.status, "budget_limit")
