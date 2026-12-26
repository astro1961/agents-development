"""Reports for one business. All arithmetic happens before the model sees the result."""

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from .store import Item, items

PLATFORMS = {"wb": "Wildberries", "ozon": "Ozon", "all": "Все площадки"}


def money(kopecks: int) -> str:
    rubles, cents = divmod(abs(kopecks), 100)
    whole = f"{rubles:,}".replace(",", " ")
    return ("−" if kopecks < 0 else "") + whole + (f",{cents:02}" if cents else "") + " ₽"


def change(net: int, previous: int) -> str:
    if previous <= 0:
        return "нет положительной базы"
    pct = (Decimal(100 * (net - previous)) / previous).quantize(
        Decimal("0.1"), rounding=ROUND_HALF_UP
    )
    return f"{pct:+.1f}%".replace(".", ",")


def label(row: Item) -> str:
    return f"{PLATFORMS[row.platform]} · {row.sku} {row.title}"


def stock(row: Item) -> str:
    if row.available is None:
        return "остаток неизвестен"
    if not row.available:
        return "нет в наличии"
    if not row.weekly_sold:
        return f"{row.available} шт., нет выкупов за неделю"
    days = Decimal(7 * row.available) / row.weekly_sold
    cover = "<0,1" if days < Decimal("0.1") else f"{days:.1f}".replace(".", ",")
    return f"{row.available} шт. ≈ {cover} дн."


def risks(rows: list[Item]) -> list[str]:
    urgent = []
    review = []
    for row in rows:
        prefix = label(row)
        if not row.available:
            urgent.append(f"{prefix} — {stock(row)}. Проверить остаток и поставку.")
        elif 7 * row.available <= 3 * row.weekly_sold:
            urgent.append(
                f"{prefix} — {stock(row)} Пополнить до недельного запаса"
                f" на {row.weekly_sold - row.available} шт."
            )
        elif row.previous > 0 and 10 * row.net <= 7 * row.previous:
            review.append(f"{prefix} — оборот {change(row.net, row.previous)}. Проверить падение.")
        elif not row.weekly_sold:
            review.append(f"{prefix} — {stock(row)}. Проверить спрос.")
    return urgent + review or ["Отклонений по заданным правилам нет."]


def groups_by_platform(rows: list[Item]) -> dict[str, list[Item]]:
    groups: dict[str, list[Item]] = defaultdict(list)
    for row in rows:
        groups[PLATFORMS[row.platform]].append(row)
    if len(groups) > 1:
        groups["Всего"] = rows
    return groups


def sales(rows: list[Item], compare: bool) -> list[str]:
    lines = []
    for title, group in groups_by_platform(rows).items():
        net = sum(row.net for row in group)
        prev = sum(row.previous for row in group)
        if compare:
            lines.append(f"{title}   {money(prev)} → {money(net)}   {change(net, prev)}")
        else:
            lines.append(
                f"{title}   {money(net)}   {change(net, prev)}"
                f"\n  Заказано {sum(r.ordered for r in group)} шт."
                f", выкуплено {sum(r.sold for r in group)}"
                f", возвраты {sum(r.returned for r in group)}"
            )
    return lines


def ranking(rows: list[Item]) -> list[str]:
    amounts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        amounts[row.sku, row.title] += row.net
    ranked = sorted(amounts.items(), key=lambda pair: (-pair[1], pair[0]))
    return [
        f"{i}. {sku} {title}   {money(net)}" for i, ((sku, title), net) in enumerate(ranked[:10], 1)
    ]


def margin(profit: int, turnover: int) -> str:
    if turnover <= 0:
        return "—"
    rate = (Decimal(100 * profit) / turnover).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rate:.1f}%".replace(".", ",")


def profit_summary(rows: list[Item]) -> list[str]:
    lines = [f"{'Площадка':<13}{'Оборот':>16}{'Марж. прибыль':>18}{'Маржа':>10}"]
    for title, group in groups_by_platform(rows).items():
        net = sum(r.net for r in group)
        if any(r.expenses is None for r in group):
            lines.append(f"{title:<13}{money(net):>16}   неполные расходы")
            continue
        profit = net - sum(r.expenses.total for r in group if r.expenses is not None)
        lines.append(f"{title:<13}{money(net):>16}{money(profit):>18}{margin(profit, net):>10}")
    return lines


def loss_makers(rows: list[Item]) -> list[str]:
    losses = sorted(
        (
            (r.net - r.expenses.total, r)
            for r in rows
            if r.expenses is not None and r.net < r.expenses.total
        ),
        key=lambda pair: pair[0],
    )
    lines = [
        f"{label(row)}\n  Оборот {money(row.net)} · убыток {money(-profit)}"
        f" · маржа {margin(profit, row.net)}"
        for profit, row in losses
    ]
    if not lines:
        lines.append("Среди позиций с полными данными убытков нет.")
    for row in rows:
        if row.expenses is None:
            lines.append(f"{label(row)} — неполные расходы, результат неизвестен.")
    return lines


def unit_economics(row: Item) -> list[str]:
    costs = row.expenses
    if costs is None:
        return [f"{label(row)} — неполные расходы, результат неизвестен."]
    profit = row.net - costs.total
    units = row.sold - row.returned
    per_unit = money(round_unit(profit, units)) if units > 0 else "—"
    lines = [
        label(row),
        f"Выкуплено {row.sold} шт. · возвраты {row.returned} шт.",
        f"  Оборот после возвратов  {money(row.net):>15}",
        f"  Себестоимость           {money(costs.cost):>15}",
        f"  Комиссия                {money(costs.commission):>15}",
        f"  Логистика               {money(costs.logistics):>15}",
        f"  Реклама                 {money(costs.advertising):>15}",
        f"  Маржинальная прибыль    {money(profit):>15}",
        f"  На единицу после возвратов {per_unit} · маржа {margin(profit, row.net)}",
    ]
    if profit < 0:
        limit = profit + costs.advertising
        if limit >= 0:
            lines.extend(
                [
                    f"До рекламы оставалось {money(limit)}. Перерасход — {money(-profit)}.",
                    f"Лимит рекламы для выхода в ноль — {money(limit)} за период",
                    "при тех же продажах и прочих затратах.",
                ]
            )
        else:
            lines.append(
                f"Даже без рекламы при тех же продажах убыток составил бы {money(-limit)}."
            )
    return lines


def round_unit(profit: int, units: int) -> int:
    return int((Decimal(profit) / units).quantize(Decimal(1), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class Reports:
    db: sqlite3.Connection
    company: str
    name: str
    end: date

    def render(self, tool: str, platform: str, days: int, sku: str = "") -> str:
        start = self.end - timedelta(days=days - 1)
        prior = start - timedelta(days=days)
        rows = items(self.db, self.company, platform, self.end, days)
        header = f"{self.name} · {PLATFORMS[platform]} · {self.end:%d.%m.%Y}"
        if not rows:
            return header + "\nНет данных за период."
        if tool == "get_stock_levels":
            levels = [
                f"{label(r)} — {r.available} шт."
                if r.available is not None
                else f"{label(r)} — нет данных"
                for r in rows
            ]
            return "\n".join([header, *levels])
        coverage = "Запас по средним выкупам за 7 дней без будущих поставок"
        if tool == "forecast_stockout":
            return "\n".join([header, coverage, *[f"{label(r)} — {stock(r)}" for r in rows]])
        period = f"{start:%d.%m.%Y} — {self.end:%d.%m.%Y}" if days > 1 else f"{start:%d.%m.%Y}"
        previous = (
            f"{prior:%d.%m.%Y} — {start - timedelta(days=1):%d.%m.%Y}"
            if days > 1
            else f"{prior:%d.%m.%Y}"
        )
        if tool in {"get_profit_summary", "get_loss_makers", "get_unit_economics"}:
            result = [
                f"{self.name} · {PLATFORMS[platform]} · {period}",
                "Маржинальная прибыль до налогов и постоянных расходов",
            ]
            if tool == "get_profit_summary":
                result.extend(profit_summary(rows))
            elif tool == "get_loss_makers":
                result.extend(loss_makers(rows))
            else:
                matches = [row for row in rows if row.sku == sku]
                if not matches:
                    result.append(
                        "Артикул не найден. Доступны " + ", ".join(sorted({r.sku for r in rows}))
                    )
                for row in matches:
                    result.extend(["", *unit_economics(row)])
            return "\n".join(result)
        lines = [
            f"{self.name} · {PLATFORMS[platform]} · {period}",
            "Оборот за вычетом возвратов, до комиссий и расходов",
        ]
        if tool == "get_top_products":
            return "\n".join(lines + ranking(rows))
        lines.append(f"Сравнение с периодом {previous}")
        if tool in ("get_sales_summary", "compare_sales", "get_daily_brief"):
            lines.extend(sales(rows, tool == "compare_sales"))
        if tool == "get_daily_brief":
            lines.extend(
                ["", "Маржинальная прибыль до налогов и постоянных расходов", *profit_summary(rows)]
            )
        if tool in ("get_problem_products", "get_daily_brief"):
            lines.extend(["", "Требуют внимания", coverage, *risks(rows)])
        return "\n".join(lines)
