"""Compare orchestration costs on the offline fixtures. No live services."""

import argparse
import json
from statistics import median
from unittest.mock import patch
from uuid import uuid4

from test_eval import CASES, NOTE, REPORT, Case, Replay

from agent.budget import Budget
from agent.config import DEFAULT_PROFILE, Profile, load_profile
from agent.observability import LOG, logging_session
from agent.routing import complexity
from agent.storage import private_dir, profile_path, write_md
from agent.study import STRATEGIES, Outcome, Study


def measure(case: Case, strategy: str, workers: int) -> tuple[bool, Outcome]:
    profile = load_profile(DEFAULT_PROFILE.with_name(case.profile + ".toml"))

    def replay(p: Profile) -> Replay:
        if NOTE in case.plan:
            notes = profile_path(p.profile_id) / "memory"
            notes.mkdir(parents=True, exist_ok=True)
            (notes / "orders.md").write_text("Маяк — отгрузка в пятницу", encoding="utf-8")
        return Replay(case)

    with patch("agent.web._tavily", return_value=[REPORT]):
        output = Study([profile], Budget(60, 30), workers=workers, executor=replay).run(
            case.question, strategy
        )
    correct = output.status == case.status and (
        case.contains in (output.answer or "") if case.status == "ok" else output.answer is None
    )
    return correct, output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=2, choices=range(1, 11))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    parser.add_argument("--strategy", choices=STRATEGIES[:-1], action="append")
    args = parser.parse_args()
    with logging_session(json_mode=False, chat=True):
        folder = private_dir(profile_path("benchmark") / "studies")
        path = folder / (uuid4().hex + ".json")
        results = {}
        for strategy in args.strategy or ["direct", "reflect", "vote", "roles"]:
            LOG.info("benchmark_started", extra={"rows": len(CASES)})
            trials = [
                (case, *measure(case, strategy, args.workers))
                for case in CASES
                for _ in range(args.repeat)
            ]
            rows = [
                {
                    "case": case.name,
                    "complexity": complexity(case.question),
                    "passed": ok,
                    **outcome.metrics(),
                }
                for case, ok, outcome in trials
            ]
            score = sum(ok for _, ok, _ in trials)
            times = [outcome.duration_ms for _, _, outcome in trials]
            results_by_stage = [r for _, _, outcome in trials for _, r in outcome.stages]
            steps = sum(r.steps for r in results_by_stage)
            calls = sum(r.tool_calls for r in results_by_stage)
            stable = sum(
                len({(r["status"], r["passed"]) for r in rows if r["case"] == case.name}) == 1
                for case in CASES
            )
            results[strategy] = {
                "passed": score,
                "cases": len(rows),
                "stable": stable if args.repeat > 1 else None,
                "median_ms": median(times),
                "steps": steps,
                "calls": calls,
                "runs": rows,
            }
            stability = f"стабильны {stable}/{len(CASES)} · " if args.repeat > 1 else ""
            print(
                f"{strategy:<10} {score}/{len(rows)} · {stability}"
                f"{steps} шагов · {calls} действий · медиана {median(times):g} мс"
            )
            LOG.info(
                "benchmark_finished", extra={"rows": score, "steps": steps, "tool_calls": calls}
            )
        report = {
            "model": "Replay",
            "repeat": args.repeat,
            "workers": args.workers,
            "api_cost_usd": 0,
            "results": results,
        }
        write_md(path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print("Отчёт", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
