"""Structured, offline weekly review and an idempotent local handoff queue."""

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from time import monotonic

from ..observability import LOG, logging_session
from ..storage import locked, private_dir, profile_path, read_md, write_md
from .analytics import Reports, money
from .store import Item, items
from .tools import sample_reports


@dataclass(frozen=True)
class Review:
    id: str
    reason: str
    platform: str
    sku: str
    reviewed: bool = False


@dataclass(frozen=True)
class Brief:
    company: str
    start: str
    end: str
    revenue_kopecks: int
    margin_kopecks: int | None
    reviews: list[Review]
    duration_ms: int
    sample: bool = True
    api_cost_usd: int = 0


def reasons(row: Item) -> list[str]:
    issues = []
    if row.expenses is None:
        issues.append("missing_costs")
    elif row.expenses.total > row.net:
        issues.append("loss")
    if row.available is None:
        issues.append("missing_stock")
    elif not row.available:
        issues.append("stockout")
    elif 7 * row.available <= 3 * row.weekly_sold:
        issues.append("low_stock")
    elif row.previous > 0 and 10 * row.net <= 7 * row.previous:
        issues.append("sales_drop")
    return issues


def weekly(reports: Reports) -> Brief:
    started = monotonic()
    rows = items(reports.db, reports.company, "all", reports.end, 7)
    if not rows:
        raise ValueError("Empty snapshot")
    revenue = sum(row.net for row in rows)
    complete = all(row.expenses is not None for row in rows)
    margin = revenue - sum(row.expenses.total for row in rows if row.expenses) if complete else None
    end = reports.end.isoformat()
    reviews = [
        Review(f"{end}-{r.platform}-{r.sku}-{issue}", issue, r.platform, r.sku)
        for r in rows
        for issue in reasons(r)
    ]
    elapsed = int((monotonic() - started) * 1000)
    LOG.info("brief_ready", extra={"rows": len(reviews), "duration_ms": elapsed})
    return Brief(
        reports.company,
        (reports.end - timedelta(days=6)).isoformat(),
        end,
        revenue,
        margin,
        reviews,
        elapsed,
    )


def _file(folder: Path, identifier: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", identifier):
        raise ValueError("Invalid review ID")
    return folder / (identifier + ".json")


def queue(add: Sequence[Review] = (), review: str | None = None) -> list[Review]:
    folder = private_dir(profile_path("marketplace") / "reviews")
    with locked(folder):
        for row in add:
            path = _file(folder, row.id)
            if not path.exists():
                write_md(path, json.dumps(asdict(row)))
        if review:
            path = _file(folder, review)
            data = json.loads(read_md(path, 4096))
            data["reviewed"] = True
            write_md(path, json.dumps(data))
        pending = [
            Review(**json.loads(read_md(path, 4096))) for path in sorted(folder.glob("*.json"))
        ]
    pending = [r for r in pending if not r.reviewed]
    LOG.info("reviews_pending", extra={"rows": len(pending)})
    return pending


_LABELS = {
    "missing_costs": "Сверить расходы",
    "loss": "Разобрать убыток",
    "missing_stock": "Уточнить остаток",
    "stockout": "Товар закончился",
    "low_stock": "Проверить поставку",
    "sales_drop": "Проверить падение продаж",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебная недельная сводка «Люмен»")
    parser.add_argument("--json", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", action="store_true")
    mode.add_argument("--pending", action="store_true")
    mode.add_argument("--review", metavar="ID")
    args = parser.parse_args()
    with logging_session(args.json, chat=True):
        try:
            if args.pending or args.review:
                rows = queue(review=args.review)
                output: dict[str, object] = {"pending": [asdict(r) for r in rows]}
            else:
                with sample_reports() as reports:
                    result = weekly(reports)
                rows = result.reviews
                output = asdict(result)
                if args.stage:
                    output["pending_count"] = len(queue(rows))
                if not args.json:
                    margin = (
                        money(result.margin_kopecks)
                        if result.margin_kopecks is not None
                        else "нет данных"
                    )
                    print("Люмен · учебные данные ·", result.start, "—", result.end)
                    print("Оборот", money(result.revenue_kopecks), "· маржинальная прибыль", margin)
            if args.json:
                print(json.dumps(output, ensure_ascii=False))
            else:
                print("Вопросов директору", len(rows))
                for row in rows:
                    print(" •", _LABELS[row.reason], row.platform, row.sku, "·", row.id)
        except (OSError, ValueError, KeyError, TypeError):
            LOG.error("brief_failed")
            print('{"status":"brief_error"}' if args.json else "Проверьте идентификатор и данные.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
