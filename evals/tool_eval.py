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
    variant: str
    trial: int
    reasoning_chars: int
    words: int | None = None
    foreign_words: int | None = None

    @property
    def passed(self) -> bool:
        return self.status == "ok" and all(self.checks.values())


_QUALITY = {
    "identity": "Назови точный ID выбранной модели и версию пакета Smith. "
    "Верни только эти два значения по одному на строке без подписей.",
    "fx": "Переведи {}, {} и {} AMD в USD по заданному курсу 400 AMD за 1 USD. "
    "Верни только JSON-объект без Markdown. Ключи — исходные суммы цифрами без пробелов, "
    "значения — целые суммы в USD.",
    "russian": "Напиши на русском языке связный текст от 150 до 200 слов о том, как составить "
    "пеший маршрут по незнакомому городу. Используй только русские буквы, без имён "
    "собственных, иностранных слов и ссылок.",
}


_CALC_HINT = (
    "При пересчёте валют обязательно вызывай calculate отдельно для каждой суммы. "
    "Используй результаты инструмента."
)
_BASE_AMOUNTS = (5000000, 7000000, 9000000)
_AMOUNTS = (
    (1234800, 4839600, 8120400),
    (2757200, 6372400, 9480800),
    (861600, 3741200, 7593200),
)


@dataclass(frozen=True)
class Probe:
    name: str
    question: str
    variant: str = "default"
    trial: int = 1
    amounts: tuple[int, ...] = _BASE_AMOUNTS


def _probes(scenario: str, pair: int | None = None) -> list[Probe]:
    if pair is not None and (scenario == "quality" or not 1 <= pair <= len(_AMOUNTS)):
        raise ValueError("invalid pair")
    if scenario == "quality":
        return [Probe(k, q.format(*_BASE_AMOUNTS)) for k, q in _QUALITY.items()]
    if scenario not in {"fx-pairs", "russian-pairs"}:
        raise ValueError("unknown probe")
    cases = []
    for n, amounts in enumerate(_AMOUNTS, 1):
        if pair is not None and pair != n:
            continue
        if scenario == "fx-pairs":
            name = "fx"
            variants = ("natural", "explicit")
            question = _QUALITY[name].format(*amounts)
        else:
            name = "russian"
            variants = ("thinking", "direct")
            question = _QUALITY[name]
        # Reverse every second pair to distribute warm connection and ordering effects.
        for variant in variants if n % 2 else variants[::-1]:
            cases.append(Probe(name, question, variant, n, amounts))
    return cases


def _validate_output(scenario: str, max_output: int | None) -> None:
    if max_output is not None and (scenario != "russian-pairs" or not 1 <= max_output <= 2400):
        raise ValueError("--max-output от 1 до 2400 доступен только для russian-pairs")


def measure_quality(
    profile: Profile,
    provider: Provider,
    *,
    scenario: str = "quality",
    pair: int | None = None,
    max_output: int | None = None,
) -> list[QualityRecord]:
    """Measure spontaneous tool use separately from answer correctness."""
    _validate_output(scenario, max_output)
    records: list[QualityRecord] = []
    if scenario == "russian-pairs" and profile.model.thinking_style != "chat_template":
        raise ValueError("russian-pairs requires chat_template provider")
    for case in _probes(scenario, pair):
        name = case.name
        fx = name == "fx"
        instructions = "Отвечай точно на языке пользователя."
        if case.variant == "explicit":
            instructions += " " + _CALC_HINT
        model = profile.model
        if scenario == "russian-pairs":
            model = replace(model, thinking=case.variant == "thinking")
        cap = {"identity": 1024, "fx": 1024, "russian": max_output or 2400}[name]
        probe = replace(
            profile,
            sessions=False,
            toolsets=(),
            confirm_tools=frozenset(),
            tools=frozenset({"calculate"}) if fx else frozenset(),
            instructions=instructions,
            model=replace(model, max_tokens=min(model.max_tokens, cap)),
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
                case.question, session, meter, events=TaskEvents(on_tool_done=meter.capture)
            )
            answer = result.answer or ""
            count = foreign = None
            if name == "identity":
                checks = {"model_and_version": answer.split() == [profile.model.name, __version__]}
            elif fx:
                expected = {str(x): x // 400 for x in case.amounts}
                observed = [
                    m.content
                    for m in session.transcript.messages
                    if m.role == "tool" and m.tool_name == "calculate" and not m.error
                ]
                checks = {
                    "amounts": _periods(answer, expected),
                    "calculated": sorted(observed) == sorted(map(str, expected.values())),
                }
            else:
                words = re.findall(r"[^\W\d_]+", answer)
                if result.answer is not None:
                    count = len(words)
                    foreign = sum(not re.fullmatch(r"[а-яА-ЯёЁ]+", w) for w in words)
                checks = {
                    "word_count": 150 <= len(words) <= 200,
                    "russian_letters": bool(words) and foreign == 0,
                }
            records.append(
                QualityRecord(
                    name,
                    result.status,
                    checks,
                    result.tool_calls,
                    meter.steps,
                    case.variant,
                    case.trial,
                    result.reasoning_chars,
                    count,
                    foreign,
                )
            )
        if _stop(result.status):
            break
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    models = ("gemini", "gemini35", "alibaba", "nvidia", "cloudflare", "local")
    parser.add_argument("--model", required=True, help=", ".join(models) + ", local:имя")
    parser.add_argument(
        "--scenario", choices=("periods", "quality", "fx-pairs", "russian-pairs"), default="periods"
    )
    parser.add_argument(
        "--pair",
        type=int,
        choices=range(1, len(_AMOUNTS) + 1),
        help="Выполнить только указанную пару",
    )
    parser.add_argument(
        "--max-output", type=int, help="Предел вывода в russian-pairs (1–2400 токенов)"
    )
    args = parser.parse_args(argv)
    try:
        _validate_output(args.scenario, args.max_output)
    except ValueError as exc:
        parser.error(str(exc))
    if args.pair is not None and args.scenario not in {"fx-pairs", "russian-pairs"}:
        parser.error("--pair требует парного сценария")
    if args.model not in models and not args.model.startswith("local:"):
        parser.error("Нужна одна из моделей: " + ", ".join(models) + ", local:имя")
    if args.scenario == "russian-pairs" and args.model != "nvidia":
        parser.error("Для russian-pairs требуется --model nvidia")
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
            if args.scenario != "periods":
                records = measure_quality(
                    profile,
                    provider,
                    scenario=args.scenario,
                    pair=args.pair,
                    max_output=args.max_output,
                )
                total = len(_probes(args.scenario, args.pair))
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
