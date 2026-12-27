"""Compare isolated executions on one task without persisting the prompt or answers."""

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from .budget import Budget
from .config import Profile, load_profile
from .core import Result, run_task
from .observability import LOG
from .providers import Provider, ProviderFailure
from .runtime import open_session, provider_for
from .storage import isolated_home, private_dir, profile_path, read_md, write_md
from .trace import TraceHook

Executor = Callable[[Profile], Provider]


def contains_term(text: str, needle: str) -> bool:
    if needle[:1].isalnum():
        left = r"(?<!\w)"
    elif needle[:1] in "+-" and needle[1:2].isdigit():
        left = r"(?<![\w+-])"
    else:
        left = ""
    right = r"(?!\w)" if needle[-1:].isalnum() else ""
    return re.search(left + re.escape(needle) + right, text) is not None


@dataclass(frozen=True)
class Run:
    name: str
    result: Result
    trace_id: str
    metrics: dict[str, int | None]
    evidence: frozenset[str]
    matched: frozenset[int]
    tool_counts: tuple[tuple[str, int], ...] = field(default=())


def diff_runs(base: Run, other: Run) -> dict[str, int | None]:
    delta: dict[str, int | None] = {}
    for key, before in base.metrics.items():
        after = other.metrics[key]
        delta[key] = None if after is None or before is None else after - before
    return delta


def boundary(bundle: Path) -> dict[str, str]:
    roles = bundle / "subagents"
    if bundle.is_symlink() or roles.is_symlink():
        raise ValueError("Invalid bundle path")
    files = [bundle / "harness.toml", bundle / "hooks.toml", *roles.glob("*.toml")]
    return {p.relative_to(bundle).as_posix(): read_md(p, 32000) for p in files}


class Probe:
    def __init__(
        self,
        bundle: Path,
        question: str,
        budget: Budget,
        *,
        require: Sequence[str] = (),
        executor: Executor = provider_for,
        workers: int = 2,
    ) -> None:
        if not bundle.is_dir() or not question.strip() or not 1 <= workers <= 8:
            raise ValueError("Invalid probe")
        self.profile = load_profile(bundle)
        self.config = boundary(bundle)
        self.question = question
        self.budget = budget
        self.executor = executor
        self.workers = workers
        self.require = tuple(dict.fromkeys(s.strip().casefold() for s in require if s.strip()))
        runs = private_dir(profile_path(self.profile.profile_id) / "probes")
        self.path = private_dir(runs / uuid4().hex)
        LOG.info("probe_started", extra={"rows": workers})

    def run(self, name: str, bundle: Path) -> Run:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", name) or not bundle.is_dir():
            raise ValueError("Invalid candidate")
        if boundary(bundle) != self.config:
            raise ValueError("Candidate changed protected configuration")
        profile = load_profile(bundle)
        target = private_dir(self.path / name)
        with (
            TemporaryDirectory() as root,
            isolated_home(Path(root)),
            open_session(profile) as session,
        ):
            trace = next((h for h in session.hooks.entries if isinstance(h, TraceHook)), None)
            if trace is None:
                trace = TraceHook(profile.profile_id, session.tools)
                session.hooks.entries = (trace, *session.hooks.entries)
            result = run_task(self.question, session, self.executor(profile), budget=self.budget)
            data = trace.last
            events = data["events"]
            answer = result.answer or ""
            citations = 0
            body = answer
            if session.web and session.web.cited:
                appendix = "\n\nИсточники\n" + session.web.links(list(session.web.cited))
                if answer.endswith(appendix):
                    body = answer.removesuffix(appendix)
                    citations = len(session.web.cited)
            folded = body.casefold()
            matched = frozenset(i for i, s in enumerate(self.require) if contains_term(folded, s))
            counts = Counter(
                str(e["tool"]) for e in events if e["event"] == "tool" and e["status"] == "ok"
            )
            evidence = frozenset(counts)
            usage = result.usage
            tokens = usage.get("total_tokens")
            if tokens is None and {"prompt_tokens", "completion_tokens"} <= usage.keys():
                tokens = usage["prompt_tokens"] + usage["completion_tokens"]
            metrics: dict[str, int | None] = {
                "steps": result.steps,
                "calls": result.tool_calls,
                "retries": sum(e["status"] in {"invalid_arguments", "retry"} for e in events),
                "errors": sum(
                    e["status"] not in {"ok", "cached", "synthesize", "retry"} for e in events
                ),
                "tokens": tokens,
                "duration_ms": result.duration_ms,
                "citations": citations,
                "coverage": 100 * len(matched) // len(self.require) if self.require else None,
            }
            write_md(target / "trajectory.json", json.dumps(data, indent=2) + "\n")
            return Run(
                name,
                result,
                data["id"],
                metrics,
                evidence,
                matched,
                tuple(sorted(counts.items())),
            )

    def compare(self, variants: dict[str, Path]) -> list[Run]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self.run, variants.keys(), variants.values()))

    def report(self, runs: Sequence[Run], selected: str = "H0") -> dict[str, object]:
        rows = [
            {
                "name": r.name,
                "status": r.result.status,
                "id": r.trace_id,
                "metrics": r.metrics,
                "diff": diff_runs(runs[0], r),
            }
            for r in runs
        ]
        report: dict[str, object] = {
            "runs": rows,
            "selected": selected,
            "remaining": {"steps": self.budget.steps, "calls": self.budget.calls},
        }
        write_md(self.path / "report.json", json.dumps(report, indent=2) + "\n")
        LOG.info("probe_finished", extra={"rows": len(runs)})
        return report


def probe_main(argv: Sequence[str]) -> int:
    from .cli import Parser
    from .improve import DEMO_BUNDLE, DEMO_TASK, ArithmeticExercise, improve

    parser = Parser(prog="python3 -m agent probe", allow_abbrev=False)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--editor", type=Path)
    parser.add_argument("--candidate", action="append", type=Path, default=[])
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--tokens", type=int, default=0)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 3600 or len(args.candidate) > 16:
        raise ValueError("Invalid probe limits")
    if args.demo:
        if args.editor or args.profile or args.candidate or args.question:
            raise ValueError("Demo is standalone")
        args.profile, args.question = DEMO_BUNDLE, DEMO_TASK
        args.require = ["19", "84"]
    if not args.profile or not args.question or (args.editor and args.candidate):
        raise ValueError("Specify a bundle and question")
    budget = Budget(args.steps, args.calls, monotonic() + args.timeout, tokens=args.tokens)
    executor: Executor = (lambda profile: ArithmeticExercise()) if args.demo else provider_for
    exp = Probe(
        args.profile,
        args.question,
        budget,
        require=args.require,
        workers=args.workers,
        executor=executor,
    )
    selection = "H0"
    try:
        if args.editor or args.demo:
            editor = load_profile(args.editor) if args.editor else None
            runs, accepted = improve(exp, editor)
            if accepted:
                selection = "Hprime"
        else:
            runs = [exp.run("H0", args.profile)]
            runs.extend(exp.compare({f"H{i}": p for i, p in enumerate(args.candidate, 1)}))
    except ProviderFailure as exc:
        print(json.dumps({"status": exc.status}) if args.json else exc.status)
        return 1
    report = exp.report(runs, selection)
    if args.json:
        print(json.dumps({**report, "path": str(exp.path)}))
    else:
        print("Профиль  Статус                 Шаги  Вызовы  Повторы  Ошибки  Полнота  Токены")
        for run in runs:
            m = run.metrics
            cov = f"{m['coverage']}%" if m["coverage"] is not None else "—"
            print(
                f"{run.name:<8} {run.result.status:<22} {m['steps']!s:>4} {m['calls']!s:>7}"
                f" {m['retries']!s:>8} {m['errors']!s:>7} {cov:>8}"
                f" {m['tokens'] if m['tokens'] is not None else '—'!s:>7}"
            )
        print("Выбран", selection)
        print("Отчёт", exp.path / "report.json")
        if selection == "Hprime":
            print("Проверенный профиль", exp.path / selection / "bundle")
    if args.demo:
        return int(selection != "Hprime")
    if args.editor:
        return int(next(r.result.status for r in runs if r.name == selection) != "ok")
    return int(any(r.result.status != "ok" for r in runs))
