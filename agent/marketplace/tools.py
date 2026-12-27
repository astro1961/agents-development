"""Wire the seller's read-only reports into the existing registry."""

import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ..observability import LOG
from ..providers import Answer
from ..tools import Arguments, InvalidArguments, Parameter, Tool, ToolCall, ToolSpec, text_arg
from .analytics import PLATFORMS, Reports
from .sample import SHOPS
from .store import initialize, sync

REPORTS = {
    "get_profit_summary": "Маржинальная прибыль и маржа по площадкам и в сумме",
    "get_loss_makers": "Убыточные артикулы по площадкам без зачёта прибыли других витрин",
    "get_unit_economics": "Расходы, прибыль на единицу и маржа одного артикула",
    "get_daily_brief": "Сводка директора за вчера с проблемами и рекомендациями",
    "get_sales_summary": "Оборот, объём заказов, выкупов и возвратов",
    "compare_sales": "Сравнить оборот с предыдущим периодом такой же длины",
    "get_top_products": "Топ товаров по обороту, объединяя одинаковые SKU",
    "get_stock_levels": "Остатки по товарам и площадкам на конец вчерашнего дня",
    "forecast_stockout": "На сколько дней хватит запасов при темпе выкупов за неделю",
    "get_problem_products": "Дефицит, падение оборота от 30% и отсутствие спроса",
}
PERIOD = {
    "get_profit_summary",
    "get_loss_makers",
    "get_unit_economics",
    "get_sales_summary",
    "compare_sales",
    "get_top_products",
    "get_problem_products",
}
HINT = "«Люмен» · учебные данные WB и Ozon. Попробуйте «сводка» или «продажи Ozon за 7 дней»."


def report_tool(name: str, reports: Reports) -> Tool:
    params = {"platform": Parameter("enum", "Площадка, all для обеих", choices=tuple(PLATFORMS))}
    if name in PERIOD:
        params["days"] = Parameter("int", "От 1 до 14 полных дней, по умолчанию 7", required=False)
    if name == "get_unit_economics":
        params["sku"] = Parameter(description="Артикул продавца из отчёта, например B02")
    spec = ToolSpec(name, REPORTS[name], params)

    def execute(args: Arguments, timeout: float) -> str:
        platform = text_arg(args, "platform")
        days = args.get("days", 7 if name in PERIOD else 1)
        if platform not in PLATFORMS or type(days) is not int or not 1 <= days <= 14:
            raise InvalidArguments
        sku = text_arg(args, "sku").strip().upper()
        if name == "get_unit_economics" and not re.fullmatch(r"[A-Z0-9_-]{1,32}", sku):
            raise InvalidArguments
        start = time.monotonic()
        try:
            result = reports.render(name, platform, days, sku)
        except (sqlite3.Error, ValueError):
            LOG.error("market_report_failed")
            raise
        elapsed = time.monotonic() - start
        LOG.info("market_report_finished", extra={"duration_ms": int(elapsed * 1000)})
        if elapsed >= timeout:
            raise TimeoutError
        return result

    return Tool(spec, execute)


@contextmanager
def sample_reports() -> Iterator[Reports]:
    """The host selects the seller, never the model. No real credentials or network."""
    LOG.info("market_demo_started")
    end = datetime.now(ZoneInfo("Europe/Moscow")).date() - timedelta(days=1)
    with closing(sqlite3.connect(":memory:")) as db:
        reports = Reports(db, "lumen", "«Люмен» · учебные данные", end)
        try:
            initialize(db)
            for shop in SHOPS:
                sync(db, reports.company, shop, end)
            db.execute("PRAGMA query_only=ON")
        except (sqlite3.Error, ValueError) as exc:
            LOG.error("market_demo_failed")
            raise ValueError("market initialization") from exc
        try:
            yield reports
        finally:
            LOG.info("market_demo_finished")


@contextmanager
def sample_tools() -> Iterator[tuple[Tool, ...]]:
    with sample_reports() as reports:
        yield tuple(report_tool(name, reports) for name in REPORTS)


_COMMANDS = {
    "прибыль": "get_profit_summary",
    "убытки": "get_loss_makers",
    "экономика": "get_unit_economics",
    "сводка": "get_daily_brief",
    "продажи": "get_sales_summary",
    "сравнение": "compare_sales",
    "топ": "get_top_products",
    "остатки": "get_stock_levels",
    "прогноз": "forecast_stockout",
    "проблемы": "get_problem_products",
}


def local_query(text: str) -> Answer | ToolCall:
    """Small deterministic interface for demos without an LLM or an API key."""
    words = text.casefold().strip(" ?!").split()
    name = _COMMANDS.get(words.pop(0)) if words else None
    aliases = {
        "wb": "wb",
        "вб": "wb",
        "wildberries": "wb",
        "ozon": "ozon",
        "озон": "ozon",
        "all": "all",
    }
    args: dict[str, str | int] = {"platform": "all"}
    if words and words[0] in aliases:
        args["platform"] = aliases[words.pop(0)]
    if name == "get_unit_economics":
        if not words:
            return Answer("Укажите артикул, например «экономика B02 Ozon за 7 дней».")
        args["sku"] = words.pop(0).upper()
        if words and words[0] in aliases and args["platform"] == "all":
            args["platform"] = aliases[words.pop(0)]
    period = " ".join(words)
    if name in PERIOD:
        if period in ("за вчера", "вчера"):
            period = "1"
        elif period in ("", "за неделю"):
            period = "7"
        match = re.fullmatch(r"(?:за )?([0-9]+)(?: д(?:ень|ня|ней))?", period)
        if match:
            args["days"] = int(match[1]) if re.fullmatch(r"[1-9][0-9]?", match[1]) else 0
            period = ""
    if name and not period:
        return ToolCall(name, args)
    return Answer(
        HINT
        + "\nКоманды — "
        + ", ".join(_COMMANDS)
        + ".\nПлощадка — WB или Ozon. Без указания — обе."
        + "\nПример — «экономика B02 Ozon за 7 дней». Период от 1 до 14 дней."
    )
