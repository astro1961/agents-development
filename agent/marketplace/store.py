"""A seller-scoped daily snapshot. Amounts are integer kopecks."""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol

from ..observability import LOG


@dataclass(frozen=True)
class Daily:
    day: date
    sku: str
    title: str
    ordered: int
    sold: int
    returned: int
    sales_kopecks: int
    refunds_kopecks: int
    available: int | None


class Marketplace(Protocol):
    @property
    def platform(self) -> str: ...

    @property
    def store_id(self) -> str: ...

    def snapshot(self, through: date) -> Iterable[Daily]:
        """Return one row per day and seller SKU, including zero-activity days."""
        ...


def initialize(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS stores (
            company TEXT NOT NULL, platform TEXT NOT NULL, store_id TEXT NOT NULL,
            PRIMARY KEY(company, platform, store_id)
        );
        CREATE TABLE IF NOT EXISTS products (
            company TEXT NOT NULL, sku TEXT NOT NULL, title TEXT NOT NULL,
            PRIMARY KEY(company, sku)
        );
        CREATE TABLE IF NOT EXISTS daily (
            company TEXT NOT NULL, platform TEXT NOT NULL, store_id TEXT NOT NULL,
            sku TEXT NOT NULL, day TEXT NOT NULL,
            ordered INTEGER NOT NULL CHECK(ordered >= 0),
            sold INTEGER NOT NULL CHECK(sold >= 0),
            returned INTEGER NOT NULL CHECK(returned >= 0),
            sales_kopecks INTEGER NOT NULL CHECK(sales_kopecks >= 0),
            refunds_kopecks INTEGER NOT NULL CHECK(refunds_kopecks >= 0),
            available INTEGER CHECK(available >= 0),
            PRIMARY KEY(company, platform, store_id, sku, day),
            FOREIGN KEY(company, platform, store_id) REFERENCES stores,
            FOREIGN KEY(company, sku) REFERENCES products
        );
    """)


def sync(db: sqlite3.Connection, company: str, source: Marketplace, through: date) -> None:
    """Atomically upsert complete daily aggregates. Replaying a snapshot is safe."""
    store = (company, source.platform, source.store_id)
    rows = list(source.snapshot(through))
    if len({(row.day, row.sku) for row in rows}) != len(rows):
        raise ValueError("Duplicate daily aggregate")
    with db:
        db.execute("INSERT OR IGNORE INTO stores VALUES (?, ?, ?)", store)
        db.executemany(
            """INSERT INTO products VALUES (?, ?, ?)
            ON CONFLICT(company,sku) DO UPDATE SET title=excluded.title""",
            ((company, row.sku, row.title) for row in rows),
        )
        db.executemany(
            """INSERT OR REPLACE INTO daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (
                    *store,
                    row.sku,
                    row.day.isoformat(),
                    row.ordered,
                    row.sold,
                    row.returned,
                    row.sales_kopecks,
                    row.refunds_kopecks,
                    row.available,
                )
                for row in rows
            ),
        )
    LOG.info("market_sync_finished", extra={"rows": len(rows)})


@dataclass(frozen=True)
class Item:
    platform: str
    store_id: str
    sku: str
    title: str
    ordered: int
    sold: int
    returned: int
    net: int
    previous: int
    weekly_sold: int
    available: int | None


def items(db: sqlite3.Connection, company: str, platform: str, end: date, days: int) -> list[Item]:
    """Compare adjacent periods, requiring a full series for each included listing."""

    start = end - timedelta(days=days - 1)
    previous = start - timedelta(days=days)
    week = end - timedelta(days=6)
    first = min(previous, week)
    rows = db.execute(
        """
        SELECT platform, store_id, sku, title,
            SUM(CASE WHEN day >= :start THEN ordered ELSE 0 END),
            SUM(CASE WHEN day >= :start THEN sold ELSE 0 END),
            SUM(CASE WHEN day >= :start THEN returned ELSE 0 END),
            SUM(CASE WHEN day >= :start THEN sales_kopecks-refunds_kopecks ELSE 0 END),
            SUM(CASE WHEN day BETWEEN :previous AND date(:start,'-1 day')
                     THEN sales_kopecks-refunds_kopecks ELSE 0 END),
            SUM(CASE WHEN day >= :week THEN sold ELSE 0 END),
            MAX(CASE WHEN day = :end THEN available END), COUNT(*)
        FROM daily JOIN products USING(company, sku)
        WHERE company = :company AND (:platform='all' OR platform=:platform)
          AND day BETWEEN :first AND :end
        GROUP BY platform, store_id, sku, title
        ORDER BY platform, store_id, sku
        """,
        {
            "start": start.isoformat(),
            "previous": previous.isoformat(),
            "week": week.isoformat(),
            "end": end.isoformat(),
            "first": first.isoformat(),
            "company": company,
            "platform": platform,
        },
    )
    result = []
    for *values, count in rows:
        if count != (end - first).days + 1:
            raise ValueError("Incomplete daily series")
        result.append(Item(*values))
    return result
