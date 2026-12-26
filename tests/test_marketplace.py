import io
import json
import sqlite3
import unittest
from collections.abc import Iterable
from contextlib import chdir, closing, redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.cli import main
from agent.config import load_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.marketplace.analytics import Reports, change, money, risks, stock
from agent.marketplace.sample import SHOPS
from agent.marketplace.store import Daily, Expenses, initialize, items, sync
from agent.marketplace.tools import REPORTS
from agent.nvidia import payload
from agent.observability import LOG_PATH
from agent.runtime import open_session
from agent.tools import InvalidArguments, ToolCall

END = date(2026, 1, 2)
PROFILE = Path(__file__).resolve().parents[1] / "agent" / "marketplace.toml"


@dataclass(frozen=True)
class Fixture:
    rows: list[Daily]
    platform: str = "wb"
    store_id: str = "wb-demo"

    def snapshot(self, through: date) -> Iterable[Daily]:
        return self.rows


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = self.enterContext(closing(sqlite3.connect(":memory:")))
        initialize(self.db)
        for shop in SHOPS:
            sync(self.db, "one", shop, END)
        self.reports = Reports(self.db, "one", "Магазин", END)

    def test_periods_and_returns(self) -> None:
        rows = items(self.db, "one", "all", END, 7)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(row.net for row in rows), 54_653_550)
        self.assertEqual(sum(row.previous for row in rows), 65_791_950)
        self.assertEqual(sum(row.sold for row in rows), 266)
        self.assertEqual(sum(row.ordered for row in rows), 308)
        self.assertEqual(sum(row.returned for row in rows), 2)
        result = self.reports.render("compare_sales", "all", 7)
        self.assertIn("27.12.2025 — 02.01.2026", result)
        self.assertIn("20.12.2025 — 26.12.2025", result)
        self.assertIn("657 919,50 ₽ → 546 535,50 ₽   -16,9%", result)

    def test_top_combines_seller_sku_not_stock(self) -> None:
        top = self.reports.render("get_top_products", "all", 7)
        self.assertEqual(top.count("L01"), 1)
        self.assertIn("1. L01 Настольная лампа   258 895 ₽", top)
        self.assertLess(top.index("B02"), top.index("T03"))
        overview = self.reports.render("forecast_stockout", "all", 1)
        self.assertEqual(overview.count("L01"), 2)
        self.assertIn("15 шт. ≈ 1,5 дн.", overview)
        self.assertIn("нет в наличии", overview)
        self.assertIn("нет выкупов за неделю", overview)

    def test_stock_thresholds_are_not_rounded_before_deciding(self) -> None:
        item = items(self.db, "one", "wb", END, 7)[0]
        item = replace(item, weekly_sold=70, available=30, net=100, previous=100)
        self.assertIn("на 40 шт.", risks([item])[0])
        self.assertNotIn("Пополнить", risks([replace(item, available=31)])[0])
        self.assertIn("неизвестен", stock(replace(item, available=None)))
        self.assertIn("-30,0%", risks([replace(item, available=45, net=70)])[0])
        self.assertNotIn("%", change(100, 0))
        self.assertEqual(money(-1), "−0,01 ₽")

    def test_companies_with_identical_store_and_sku_ids(self) -> None:
        before = self.reports.render("get_daily_brief", "all", 1)
        other = [
            replace(row, title="Другой товар", sales_kopecks=1)
            for row in SHOPS[0].snapshot(END)
            if row.sku == "L01"
        ]
        sync(self.db, "two", Fixture(other), END)
        self.assertEqual(before, self.reports.render("get_daily_brief", "all", 1))
        result = Reports(self.db, "two", "Другой", END).render("get_top_products", "all", 7)
        self.assertIn("Другой товар   0,07 ₽", result)
        self.assertNotIn("Настольная", result)
        self.assertEqual(items(self.db, "missing", "all", END, 7), [])

    def test_repeat_and_atomic_correction(self) -> None:
        before = items(self.db, "one", "all", END, 7)
        sync(self.db, "one", SHOPS[0], END)
        self.assertEqual(items(self.db, "one", "all", END, 7), before)
        row = next(SHOPS[0].snapshot(END))
        with self.assertRaises(sqlite3.IntegrityError):
            sync(
                self.db,
                "one",
                Fixture(
                    [
                        replace(row, sales_kopecks=1),
                        replace(row, day=END - timedelta(days=1), sold=-1),
                    ]
                ),
                END,
            )
        self.assertEqual(items(self.db, "one", "all", END, 7), before)
        with self.assertRaises(ValueError):
            sync(self.db, "one", Fixture([row, row]), END)
        sync(self.db, "one", Fixture([replace(row, sales_kopecks=row.sales_kopecks + 100)]), END)
        self.assertEqual(sum(r.net for r in items(self.db, "one", "all", END, 7)), 54_653_650)

    def test_profit_total_uses_combined_turnover(self) -> None:
        report = self.reports.render("get_profit_summary", "all", 7)
        self.assertIn("72 630,15 ₽", report)
        self.assertIn("21 270 ₽", report)
        self.assertEqual(
            " ".join(report.splitlines()[-1].split()), "Всего 546 535,50 ₽ 93 900,15 ₽ 17,2%"
        )
        self.assertIn("Маржинальная прибыль", self.reports.render("get_daily_brief", "all", 1))

    def test_unit_costs_and_returns_are_scoped_to_store(self) -> None:
        ozon = next(row for row in items(self.db, "one", "ozon", END, 7) if row.sku == "B02")
        self.assertEqual((ozon.sold, ozon.returned, ozon.net), (14, 1, 4797000))
        self.assertEqual(ozon.expenses, Expenses(2730000, 959400, 270000, 1260000))
        report = self.reports.render("get_unit_economics", "all", 7, "B02")
        for text in ("−324,92 ₽", "15 450,50 ₽", "8 376 ₽", "572,24 ₽"):
            self.assertIn(text, report)
        self.assertNotIn("Ночник", report)
        losses = self.reports.render("get_loss_makers", "all", 7)
        self.assertIn("Ozon · B02", losses)
        self.assertIn("убыток 4 224 ₽", losses)
        self.assertNotIn("Wildberries · B02", losses)
        self.assertIn("убытков нет", self.reports.render("get_loss_makers", "wb", 7))

    def test_no_margin_for_zero_turnover_or_zero_net_units(self) -> None:
        report = self.reports.render("get_unit_economics", "ozon", 1, "B02")
        self.assertIn("после возвратов — · маржа —", report)
        self.assertIn("Даже без рекламы", report)
        self.assertNotIn("Лимит рекламы", report)
        self.assertIn("−2 160 ₽", report)

    def test_incomplete_costs_do_not_inflate_profit(self) -> None:
        row = next(SHOPS[0].snapshot(END))
        sync(self.db, "one", Fixture([replace(row, expenses=None)]), END)
        report = self.reports.render("get_profit_summary", "all", 7)
        self.assertEqual(report.count("неполные расходы"), 2)
        self.assertIn("21 270 ₽", report)
        self.assertNotIn("93 900,15 ₽", report)
        self.assertIn(
            "неполные расходы", self.reports.render("get_unit_economics", "wb", 7, row.sku)
        )
        self.assertIn("результат неизвестен", self.reports.render("get_loss_makers", "wb", 7))
        self.assertIn("546 535,50 ₽", self.reports.render("get_sales_summary", "all", 7))

    def test_partial_history_not_counted_as_zero(self) -> None:
        row = next(SHOPS[0].snapshot(END))
        sync(self.db, "two", Fixture([row]), END)
        with self.assertRaises(ValueError):
            items(self.db, "two", "all", END, 1)


class MarketplaceTests(unittest.TestCase):
    def test_local_reports(self) -> None:
        with open_session(load_profile(PROFILE)) as session:
            for query, expected in [
                ("сводка", "71 836,50 ₽"),
                ("продажи Ozon за 7 дней", "215 900 ₽"),
                ("сравнение WB 14", "+4,2%"),
                ("топ за неделю", "258 895 ₽"),
                ("остатки Озон", "35 шт."),
                ("прогноз вб", "1,5 дн."),
                ("проблемы", "-68,3%"),
            ]:
                with self.subTest(query=query):
                    result = run_task(query, session, DemoProvider())
                    self.assertEqual((result.status, result.tool_calls), ("ok", 1))
                    self.assertIn(expected, result.answer or "")
                    self.assertIn("учебные данные", result.answer or "")
            self.assertEqual(
                run_task("топ 15", session, DemoProvider()).status, "invalid_arguments"
            )
            self.assertEqual(
                run_task("продажи 0", session, DemoProvider()).status, "invalid_arguments"
            )

    def test_model_cannot_choose_company_or_sql(self) -> None:
        with open_session(load_profile(PROFILE.with_name("marketplace-nvidia.toml"))) as session:
            data = payload(session.request("test", ()))
            functions = [tool["function"] for tool in data["tools"]]
            self.assertEqual({f["name"] for f in functions}, set(REPORTS))
            for f in functions:
                allowed = {"platform", "days"}
                if f["name"] == "get_unit_economics":
                    allowed.add("sku")
                    self.assertIn("sku", f["parameters"]["required"])
                self.assertLessEqual(set(f["parameters"]["properties"]), allowed)
            for key in ("company", "sql", "store_id"):
                with self.assertRaises(InvalidArguments):
                    session.resolve(ToolCall("get_daily_brief", {"platform": "all", key: "other"}))
            invalid = ToolCall("get_daily_brief", {"platform": "other"})
            with self.assertRaises(InvalidArguments):
                session.resolve(invalid).execute(invalid.arguments, 1)
            with self.assertRaises(PermissionError):
                session.resolve(ToolCall("calculate", {"expression": "1+1"}))

    def test_offline_cli_and_private_logs(self) -> None:
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("agent.nvidia.HTTPSConnection") as http,
        ):
            code = main(["--json", "--profile", str(PROFILE), "продажи WB за вчера"])
            http.assert_not_called()
        self.assertEqual((code, err.getvalue()), (0, ""))
        answer = json.loads(out.getvalue())["answer"]
        self.assertNotIn("Ozon", answer)
        self.assertIn("51 445 ₽", answer)
        logs = LOG_PATH.read_text()
        self.assertIn("market_report_finished", logs)
        self.assertNotIn("51 445", logs)
        self.assertNotIn("Люмен", logs)
        self.assertNotIn("продажи", logs)

    def test_economics_commands_and_limits(self) -> None:
        with open_session(load_profile(PROFILE)) as session:
            for question, text in [
                ("экономика b02 Ozon за 7 дней", "−324,92 ₽"),
                ("экономика WB B02", "572,24 ₽"),
                ("прибыль за неделю", "93 900,15 ₽"),
                ("убытки Ozon", "4 224 ₽"),
                ("экономика demo", "Артикул не найден"),
            ]:
                result = run_task(question, session, DemoProvider())
                self.assertEqual(result.tool_calls, 1)
                self.assertIn(text, result.answer or "")
            for query in ("экономика B02 15", "экономика B02'", "убытки 0"):
                self.assertEqual(
                    run_task(query, session, DemoProvider()).status, "invalid_arguments"
                )
            with self.assertRaises(InvalidArguments):
                session.resolve(ToolCall("get_unit_economics", {"platform": "all", "days": "1"}))

    def test_guided_demo_runs_engine_offline(self) -> None:
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        out = io.StringIO()
        with (
            redirect_stdout(out),
            patch("agent.chat.api_key") as key,
            patch("agent.nvidia.HTTPSConnection") as http,
        ):
            self.assertEqual(main(["chat", "--demo"]), 0)
        key.assert_not_called()
        http.assert_not_called()
        text = out.getvalue()
        self.assertIn("учебные данные", text)
        self.assertIn("04 / 04", text)
        self.assertIn("−4 224 ₽", text)
        self.assertIn("15 450,50 ₽", text)
        self.assertEqual(text.count("✓ get_unit_economics"), 2)
        logs = LOG_PATH.read_text()
        self.assertEqual(logs.count("market_report_finished"), 4)
        self.assertIn("market_walkthrough_finished", logs)
        self.assertNotIn("B02", logs)
        self.assertNotIn("4 224", logs)

    def test_chat_reset_and_tools(self) -> None:
        commands = "/tools\nсводка\n/new\nпрогноз Ozon\n/exit\n"
        out = io.StringIO()
        with patch("sys.stdin", io.StringIO(commands)), redirect_stdout(out):
            self.assertEqual(main(["chat", "--profile", str(PROFILE)]), 0)
        text = out.getvalue()
        self.assertNotIn("search_demo_jobs", text)
        self.assertIn("get_daily_brief(platform)", text)
        self.assertIn("20 шт. ≈ 2,0 дн.", text)
