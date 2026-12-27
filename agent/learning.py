"""Verified reusable fragments and opt-in local review drafts."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from .budget import Budget
from .capabilities import Capability
from .config import Profile
from .core import Result
from .harness import Session
from .hooks import Hook, TaskContext
from .improve import INV, Patch, improve, improved, preserves
from .observability import LOG
from .probe import Probe, Run, diff_runs
from .providers import ProviderFailure
from .storage import has_secret, locked, private_dir, profile_path, read_md, write_md

_MAX_STAGING = 32


def _root(profile: Profile) -> Path:
    return private_dir(profile_path(profile.profile_id) / "improvement_harness")


def _read_patch(path: Path) -> Patch:
    data = json.loads(read_md(path, 12000))
    if not isinstance(data, dict) or set(data) != {"file", "text"}:
        raise ValueError("Invalid fragment")
    return Patch(data["file"], data["text"])


class Reflector:
    def __init__(self, profile: Profile) -> None:
        self.root = _root(profile)
        self.index = self.root / "EXPERIENCE.md"

    def save(self, runs: list[Run], accepted: dict[str, Patch]) -> int:
        if len(runs) < 3 or runs[-1].name != "Hprime" or not improved(runs[0], runs[-1]):
            return 0
        base, final = runs[0], runs[-1]
        count = 0
        with locked(self.root):
            folder = private_dir(self.root / "fragments")
            text = read_md(self.index, 256000) or "# Проверенные правила\n"
            for run in runs[1:-1]:
                if run.name not in accepted or not improved(base, run):
                    continue
                # A joint run must retain the individual improvement too.
                benefit = diff_runs(base, run)
                if not preserves(run, final):
                    continue
                edit = accepted[run.name]
                fragment = json.dumps(asdict(edit), ensure_ascii=False)
                key = hashlib.sha256(fragment.encode()).hexdigest()[:20]
                if f"- {key} " in text:
                    continue
                topic = ", ".join(sorted(run.evidence)) or "ответ"
                row = (
                    f"- {key} | {topic} | {edit.file} | "
                    f"Δ полноты {benefit['coverage']}, ошибок {benefit['errors']}, "
                    f"повторов {benefit['retries']}, ссылок {benefit['citations']} | "
                    f"{base.trace_id} → {run.trace_id} → {final.trace_id}\n"
                )
                if len(text) + len(row) > 256000 or has_secret(row):
                    continue
                write_md(folder / f"{key}.json", fragment)
                text += row
                count += 1
            if count:
                write_md(self.index, text)
        LOG.info("experience_verified", extra={"rows": count})
        return count

    def relevant(self, question: str, base: Run) -> str:
        text = read_md(self.index, 256000)
        if not text:
            return ""
        folder = private_dir(self.root / "fragments")
        terms = re.findall(r"[^\W_]{3,}", " ".join(sorted(base.evidence)) + " " + question)[:16]
        if not terms:
            return ""
        deadline = monotonic() + 5.0
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE lessons USING fts5(topic, fragment)")
            db.set_progress_handler(lambda: int(monotonic() >= deadline), 10000)
            for key, topic in re.findall(r"(?m)^- ([a-f0-9]{20}) \| ([^|]+)", text):
                if monotonic() >= deadline:
                    break
                try:
                    patch = _read_patch(folder / f"{key}.json")
                except (ValueError, OSError):
                    LOG.warning("experience_fragment_skipped")
                    continue
                db.execute(
                    "INSERT INTO lessons VALUES (?,?)", (topic, patch.file + " " + patch.text)
                )
            query = " OR ".join(f'"{word}"*' for word in terms)
            rows = db.execute(
                "SELECT fragment FROM lessons WHERE lessons MATCH ? ORDER BY rank LIMIT 3", (query,)
            )
            return "\n".join(row[0] for row in rows)


class LearningHook(Hook):
    def __init__(self, profile: Profile) -> None:
        self.profile = profile
        self.staging = private_dir(_root(profile) / "staging")
        self.latest = ""

    def on_task_start(self, ctx: TaskContext) -> None:
        self.latest = ""

    def on_task_end(self, ctx: TaskContext, result: Result) -> None:
        if (
            result.steps < self.profile.limits.learning_steps
            or "private" in ctx.flags
            or result.status in {"cancelled", "forbidden_tool", "budget_limit", "timeout"}
            or has_secret(ctx.question)
            or has_secret(result.answer or "")
        ):
            return
        if any(item.error for item in ctx.observations) or result.status == "invalid_arguments":
            suggestion = INV
        elif "citation_retry" in ctx.flags:
            suggestion = Patch(
                "guardrails.md", "Перед ответом проверь номера источников по результатам поиска."
            )
        else:
            suggestion = Patch(
                "guardrails.md", "До ответа проверь, что для каждой части вопроса получены данные."
            )
        encoded = json.dumps(asdict(suggestion), ensure_ascii=False)
        key = hashlib.sha256(encoded.encode()).hexdigest()[:12]
        folder = private_dir(self.staging)
        write_md(folder / f"{key}.json", encoded)
        files = sorted(folder.glob("*.json"), key=lambda f: f.lstat().st_mtime_ns, reverse=True)
        for stale in files[_MAX_STAGING:]:
            stale.unlink(missing_ok=True)
        self.latest = key
        LOG.info("review_staged", extra={"steps": result.steps})


class Learning(Capability):
    commands = {
        "/drafts": "показать черновики проверок",
        "/probe": "проверить черновик по ID и вопросу",
    }

    def __init__(self, profile: Profile) -> None:
        if not profile.bundle:
            raise ValueError("Learning requires a bundle")
        self.hook = LearningHook(profile)

    def hooks(self) -> tuple[Hook, ...]:
        return (self.hook,)

    def notice(self) -> str:
        return f"Черновик {self.hook.latest} · /drafts" if self.hook.latest else ""

    def local(self, session: Session, line: str) -> str | None:
        parts = line.strip().split(None, 1)
        if not parts:
            return None
        cmd = parts[0].casefold()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd not in self.commands:
            return None
        folder = private_dir(self.hook.staging)
        try:
            if cmd == "/drafts":
                files = sorted(
                    (f for f in folder.glob("*.json") if not f.is_symlink() and f.is_file()),
                    key=lambda f: f.lstat().st_mtime_ns,
                    reverse=True,
                )
                rows: list[str] = []
                for path in files:
                    try:
                        rows.append(f"{path.stem} · {_read_patch(path).text}")
                    except (ValueError, OSError):
                        LOG.warning("draft_skipped")
                        continue
                    if len(rows) == 10:
                        break
                return "\n".join(rows) or "Черновиков нет."
            key, _, question = arg.partition(" ")
            bundle = session.profile.bundle
            if not bundle or not re.fullmatch("[0-9a-f]{12}", key) or not question.strip():
                return "Укажите /probe ID вопрос. Запрос выполнится до трёх раз."
            edit = _read_patch(folder / f"{key}.json")
            limits = session.profile.limits
            budget = Budget(
                3 * limits.max_steps,
                3 * limits.max_tool_calls,
                monotonic() + 3 * limits.timeout_seconds,
                tokens=3 * limits.max_total_tokens,
            )
            exp = Probe(bundle, question, budget, workers=1)
            runs, accepted = improve(exp, draft={"inv": edit})
            exp.report(runs, "Hprime" if accepted else "H0")
            status = "Улучшение подтверждено" if accepted else "Выигрыш не подтверждён"
            return f"{status} · {exp.path / 'report.json'}"
        except (ValueError, ProviderFailure, OSError):
            LOG.warning("draft_probe_failed")
            return "Проверьте ID, файлы профиля и настройки модели."
