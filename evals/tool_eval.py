"""Three isolated synthetic SSE turns. No file, web or memory tools are available."""

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace

from agent.config import LocalConfigError, Profile, apply_model, load_profile
from agent.core import run_task
from agent.guard import TaskEvents
from agent.llm import compatible_provider
from agent.observability import logging_session
from agent.providers import Decision, ModelResponse, Provider, ProviderFailure, Request
from agent.runtime import open_session
from agent.tools import ToolCall

CASES = (
    {"2026-07": (7411, 2135)},
    {"2026-08": (8431, 3476)},
    {"2026-09": (7251, 4918), "2026-10": (8264, 1793)},
)


@dataclass(frozen=True)
class Step:
    phase: str
    ms: int
    prompt_tokens: int | None
    reply_tokens: int | None
    total_tokens: int | None
    reserved_tokens: int
    required_context: int | None


@dataclass(frozen=True)
class Record:
    status: str
    calls_ok: bool
    periods_ok: bool
    steps: list[Step]

    @property
    def passed(self) -> bool:
        return self.status == "ok" and self.calls_ok and self.periods_ok


class Meter:
    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self.steps: list[Step] = []
        self.calls: list[str] = []

    def capture(self, call: ToolCall, ms: float, failed: bool) -> None:
        expression = str(call.arguments.get("expression", "")).replace(" ", "")
        self.calls.append(expression if not failed and call.name == "calculate" else "")

    def complete(self, request: Request, *, timeout: float) -> ModelResponse | Decision:
        start = time.monotonic()
        usage: dict[str, int] = {}
        try:
            result = self.provider.complete(request, timeout=timeout)
            if isinstance(result, ModelResponse):
                usage = result.usage
            return result
        except ProviderFailure as exc:
            usage = exc.usage
            raise
        finally:
            phase = "after_tool" if request.messages[-1].role == "tool" else "before_tool"
            count = usage.get("prompt_tokens")
            reserve = request.model.max_tokens
            self.steps.append(
                Step(
                    phase,
                    round((time.monotonic() - start) * 1000),
                    count,
                    usage.get("completion_tokens"),
                    usage.get("total_tokens"),
                    reserve,
                    None if count is None else count + reserve,
                )
            )


def _periods(answer: str, expected: dict[str, int]) -> bool:
    try:
        pairs = json.loads(answer, object_pairs_hook=list)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(pairs, list)
        and len(pairs) == len(expected)
        and all(isinstance(p, tuple) and type(p[1]) is int for p in pairs)
        and dict(pairs) == expected
    )


def measure(profile: Profile, provider: Provider) -> list[Record]:
    profile = replace(
        profile,
        sessions=False,
        tools=frozenset({"calculate"}),
        toolsets=(),
        confirm_tools=frozenset(),
        instructions="Выполни задание точно. Для вычислений обязательно вызывай calculate.",
        limits=replace(profile.limits, max_steps=4, max_tool_calls=3, timeout_seconds=90),
    )
    records: list[Record] = []
    with open_session(profile) as session:
        for case in CASES:
            expressions = {key: f"{x}-{y}" for key, (x, y) in case.items()}
            query = "Для каждого периода вызови calculate ровно один раз с данным выражением. "
            query += (
                "Верни только JSON-объект с теми же ключами и целыми результатами без Markdown. "
            )
            query += json.dumps(expressions)
            meter = Meter(provider)
            result = run_task(query, session, meter, events=TaskEvents(on_tool_done=meter.capture))
            records.append(
                Record(
                    result.status,
                    sorted(meter.calls) == sorted(expressions.values()),
                    _periods(result.answer or "", {k: x - y for k, (x, y) in case.items()}),
                    meter.steps,
                )
            )
            if result.status.startswith("local_") or result.status in {
                "auth_error",
                "rate_limit",
                "provider_error",
                "timeout",
            }:
                break
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="gemini, gemini35, local, local:имя")
    args = parser.parse_args()
    if args.model not in ("gemini", "gemini35", "local") and not args.model.startswith("local:"):
        parser.error("Ожидается gemini, gemini35, local или local:имя")
    with logging_session(True):
        try:
            profile = apply_model(load_profile(), args.model)
            provider = compatible_provider(profile.model, emit=lambda _: None)
        except LocalConfigError:
            print(json.dumps({"status": "local_config"}))
            return 2
        if not provider:
            print(json.dumps({"status": "missing_key"}))
            return 2
        try:
            records = measure(profile, provider)
        finally:
            provider.close()
    passed = sum(r.passed for r in records)
    print(
        json.dumps(
            {
                "model": profile.model.name,
                "passed": passed,
                "total": len(CASES),
                "turns": [asdict(r) for r in records],
            }
        )
    )
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
