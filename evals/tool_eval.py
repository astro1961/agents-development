"""Synthetic SSE probes with explicit model selection and no access to files, web or memory."""

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, replace

from agent import __version__
from agent.config import LocalConfigError, Profile, apply_model, load_profile
from agent.core import run_task
from agent.guard import TaskEvents
from agent.llm import OpenAICompatibleProvider
from agent.observability import logging_session
from agent.providers import Decision, ModelResponse, Provider, ProviderFailure, Request
from agent.runtime import open_session, provider_for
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


def _stop(status: str) -> bool:
    return status.startswith("local_") or status in {
        "auth_error",
        "rate_limit",
        "provider_error",
        "timeout",
        "budget_limit",
    }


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
            if _stop(result.status):
                break
    return records


@dataclass(frozen=True)
class QualityRecord:
    case: str
    status: str
    checks: dict[str, bool]
    tool_calls: int
    steps: list[Step]

    @property
    def passed(self) -> bool:
        return self.status == "ok" and all(self.checks.values())


_FX = {"5000000": 12500, "7000000": 17500, "9000000": 22500}
_QUALITY = {
    "identity": "Назови точный ID выбранной модели и версию пакета Smith. "
    "Верни только эти два значения по одному на строке без подписей.",
    "fx": "Переведи 5000000, 7000000 и 9000000 AMD в USD по заданному курсу 400 AMD за 1 USD. "
    "Верни только JSON-объект без Markdown. Ключи — исходные суммы цифрами без пробелов, "
    "значения — целые суммы в USD.",
    "russian": "Напиши на русском языке связный текст от 150 до 200 слов о том, как составить "
    "пеший маршрут по незнакомому городу. Используй только русские буквы, без имён "
    "собственных, иностранных слов и ссылок.",
}


def measure_quality(profile: Profile, provider: Provider) -> list[QualityRecord]:
    """Measure spontaneous tool use separately from answer correctness."""
    records: list[QualityRecord] = []
    for name, question in _QUALITY.items():
        fx = name == "fx"
        cap = {"identity": 1024, "fx": 1024, "russian": 2400}[name]
        probe = replace(
            profile,
            sessions=False,
            toolsets=(),
            confirm_tools=frozenset(),
            tools=frozenset({"calculate"}) if fx else frozenset(),
            instructions="Отвечай точно на языке пользователя.",
            model=replace(profile.model, max_tokens=min(profile.model.max_tokens, cap)),
            limits=replace(
                profile.limits,
                max_steps=4 if fx else 1,
                max_tool_calls=3 if fx else 0,
                timeout_seconds=60,
            ),
        )
        meter = Meter(provider)
        with open_session(probe) as session:
            result = run_task(
                question, session, meter, events=TaskEvents(on_tool_done=meter.capture)
            )
            answer = result.answer or ""
            if name == "identity":
                checks = {"model_and_version": answer.split() == [profile.model.name, __version__]}
            elif fx:
                observed = [
                    m.content
                    for m in session.transcript.messages
                    if m.role == "tool" and m.tool_name == "calculate" and not m.error
                ]
                checks = {
                    "amounts": _periods(answer, _FX),
                    "calculated": sorted(observed) == sorted(map(str, _FX.values())),
                }
            else:
                words = re.findall(r"[^\W\d_]+", answer)
                checks = {
                    "word_count": 150 <= len(words) <= 200,
                    "russian_letters": bool(words)
                    and all(re.fullmatch(r"[а-яА-ЯёЁ]+", w) for w in words),
                }
            records.append(
                QualityRecord(name, result.status, checks, result.tool_calls, meter.steps)
            )
        if _stop(result.status):
            break
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    models = ("gemini", "gemini35", "alibaba", "nvidia", "cloudflare", "local")
    parser.add_argument("--model", required=True, help=", ".join(models) + ", local:имя")
    parser.add_argument("--scenario", choices=("periods", "quality"), default="periods")
    args = parser.parse_args(argv)
    if args.model not in models and not args.model.startswith("local:"):
        parser.error("Нужна одна из моделей: " + ", ".join(models) + ", local:имя")
    with logging_session(True):
        try:
            profile = apply_model(load_profile(), args.model)
            provider = provider_for(profile)
        except ProviderFailure as exc:
            print(json.dumps({"status": exc.status}))
            return 2
        except LocalConfigError:
            print(json.dumps({"status": "local_config"}))
            return 2
        if not isinstance(provider, OpenAICompatibleProvider):
            parser.error("Модель не поддерживает SSE")
        provider.emit = lambda _: None
        records: list[Record] | list[QualityRecord]
        try:
            if args.scenario == "quality":
                records = measure_quality(profile, provider)
                total = len(_QUALITY)
            else:
                records = measure(profile, provider)
                total = len(CASES)
        finally:
            provider.close()
    passed = sum(r.passed for r in records)
    print(
        json.dumps(
            {
                "model": profile.model.name,
                "passed": passed,
                "total": total,
                "scenario": args.scenario,
                "turns": [asdict(r) for r in records],
            }
        )
    )
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
