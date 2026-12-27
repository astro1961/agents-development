"""Measured strategy selection, scoped caching and optional escalation."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from .config import Profile
from .observability import LOG
from .probe import contains_term
from .storage import has_secret, read_md

if TYPE_CHECKING:
    from .study import Outcome, Study


def complexity(question: str) -> str:
    if len(question) > 2000:
        return "long"
    if (
        len(question) > 100
        or question.count("?") > 1
        or re.search(r"сравни|проверь|разбер|\bплан", question, re.I)
    ):
        return "compound"
    return "short"


def choose(source: Path | dict[str, object], question: str, remaining: int) -> str:
    from .study import STRATEGIES

    data = json.loads(read_md(source, 4000000)) if isinstance(source, Path) else source
    group = complexity(question)
    ranked = []
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, dict):
        raise ValueError("Expected a benchmark report")
    for name, summary in results.items():
        if name not in STRATEGIES or name == "document" or not isinstance(summary, dict):
            continue
        runs = summary.get("runs")
        if not isinstance(runs, list):
            continue
        rows = [
            r
            for r in runs
            if isinstance(r, dict)
            and r.get("complexity") == group
            and type(r.get("passed")) is bool
            and type(r.get("steps")) is int
            and r["steps"] >= 0
            and type(r.get("duration_ms")) is int
            and r["duration_ms"] >= 0
        ]
        if not rows or max(r["steps"] for r in rows) > remaining:
            continue
        score = -sum(r["passed"] for r in rows) / len(rows)
        steps = sum(r["steps"] for r in rows) / len(rows)
        latency = sum(r["duration_ms"] for r in rows) / len(rows)
        ranked.append((score, steps, latency, name))
    return min(ranked)[-1] if ranked else "direct"


@dataclass
class Router:
    study: "Study"
    require: tuple[str, ...] = ()
    stronger: Profile | None = None
    cache: bool = False
    _answers: dict[tuple[str, str, tuple[str, ...]], tuple[str, bool | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def _can_cache(self) -> bool:
        if not self.cache:
            return False
        profiles = (*self.study.profiles, *([self.stronger] if self.stronger else ()))
        return not any("web" in p.toolsets for p in profiles)

    def run(self, question: str, strategy: str) -> "Outcome":
        from .study import Outcome, Study

        required = tuple(
            dict.fromkeys(item.strip().casefold() for item in self.require if item.strip())
        )
        key = (strategy, question.strip(), required)
        if self._can_cache():
            with self._lock:
                hit = self._answers.get(key)
            if hit is not None:
                LOG.info("route_cache_hit")
                return Outcome("ok", hit[0], [], 0, hit[1])

        def verified(text: str) -> bool:
            folded = text.casefold()
            return all(contains_term(folded, item) for item in required)

        result = self.study.run(question, strategy, verify=verified if required else None)
        if (
            self.stronger
            and self.study.budget.has_step()
            and monotonic() < self.study.budget.deadline
            and result.status
            in {"no_consensus", "verification_failed", "invalid_response", "output_limit"}
        ):
            LOG.info("route_escalated")
            fallback = Study([self.stronger], self.study.budget, executor=self.study.executor)
            other = fallback.run(question, "direct", verify=verified if required else None)
            result = Outcome(
                other.status,
                other.answer,
                result.stages + [(len(self.study.profiles), stage) for _, stage in other.stages],
                result.duration_ms + other.duration_ms,
                result.candidate_passed,
            )
        if (
            self._can_cache()
            and result.answer
            and not has_secret(question)
            and not has_secret(result.answer)
        ):
            with self._lock:
                if len(self._answers) < 32:
                    self._answers[key] = (result.answer, result.candidate_passed)
        return result
