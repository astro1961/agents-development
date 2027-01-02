"""Regression tests covering all confirmed defects from the 2026-12-28 Smith audit."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from agent.budget import Budget
from agent.chat import (
    _MAX_HISTORY_BYTES,
    _PrivateFileHistory,
    chat_loop,
    format_approval_preview,
)
from agent.cli import _ERRORS, main, smith_main
from agent.config import apply_model, load_profile
from agent.core import run_task
from agent.demo import DemoProvider, calculate
from agent.files import Workspace
from agent.guard import Deny, TaskEvents
from agent.markdown import _display_width, render_markdown
from agent.observability import LOG, logging_session
from agent.providers import Answer, ModelResponse, ProviderFailure, ToolBatch
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, isolated_home, profile_path, read_builtin_text
from agent.tables import Tables, parse_numeric
from agent.tasks import Tasks
from agent.tools import ActionError, InvalidArguments, ToolCall


def _stub(*decisions: object) -> Mock:
    client = Mock()
    client.complete.side_effect = [
        d if isinstance(d, Exception) else ModelResponse(d)  # type: ignore[arg-type]
        for d in decisions
    ]
    return client


def _build_formula_xlsx(*, cached: str | None) -> bytes:
    v_tag = f"<v>{cached}</v>" if cached is not None else ""
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="inlineStr"><is><t>Item</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>Amount</t></is></c></row>'
        '<row r="2"><c r="A2" t="inlineStr"><is><t>One</t></is></c>'
        '<c r="B2"><v>30</v></c></row>'
        '<row r="3"><c r="A3" t="inlineStr"><is><t>Calc</t></is></c>'
        f'<c r="B3"><f>3*4</f>{v_tag}</c></row>'
        "</sheetData></worksheet>"
    ).encode()
    wb_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        b'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        b'<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
        b'2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


class AuditRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(os.environ, {"LANG": "C.UTF-8", "HOME": str(self.base)}, clear=True)
        )
        self.enterContext(isolated_home(self.base / "state"))
        self.work = self.base / "files"
        self.work.mkdir()
        self.enterContext(contextlib.chdir(self.work))
        self.profile = replace(load_profile(), workspace=self.work)
        self.fs = Workspace(self.work)
        self.tables = Tables(self.fs)
        self.net = self.enterContext(
            patch(
                "agent.web._tavily",
                return_value=[
                    {"title": "Example", "url": "https://example.org/report", "content": "Тест"}
                ],
            )
        )

    def test_p1_1_private_history_sessions_false_memory_cmds_and_rotation(self) -> None:
        # 1. /private and /remember never land in history.jsonl.
        pipe = self.enterContext(create_pipe_input())
        self.enterContext(create_app_session(input=pipe, output=DummyOutput()))
        with open_session(self.profile, chat=True) as session:
            pipe.send_text(
                "/remember secret-note\r/private\rprivate-marker\r/new\rnormal-line\r/exit\r"
            )
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(sys.stdin, "isatty", return_value=True),
                patch.object(sys.stdout, "isatty", return_value=True),
                patch("agent.chat._build_provider", return_value=DemoProvider()),
            ):
                chat_loop(session, _ERRORS)
            hist_path = profile_path(self.profile.profile_id) / "history.jsonl"
            content = hist_path.read_text(encoding="utf-8") if hist_path.exists() else ""
            self.assertNotIn("private-marker", content)
            self.assertNotIn("secret-note", content)
            self.assertIn("normal-line", content)

        # 2. sessions=False must not create history.jsonl.
        no_sess = replace(self.profile, profile_id="nosess", sessions=False)
        pipe2 = self.enterContext(create_pipe_input())
        self.enterContext(create_app_session(input=pipe2, output=DummyOutput()))
        with open_session(no_sess, chat=True) as session:
            pipe2.send_text("hello-nosess\r/exit\r")
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(sys.stdin, "isatty", return_value=True),
                patch.object(sys.stdout, "isatty", return_value=True),
                patch("agent.chat._build_provider", return_value=DemoProvider()),
            ):
                chat_loop(session, _ERRORS)
            self.assertFalse((profile_path("nosess") / "history.jsonl").exists())

        # 3. History rotates cleanly past _MAX_HISTORY_BYTES retaining newest entries with 0600.
        rot_path = self.base / "rot_history.jsonl"
        hist = _PrivateFileHistory(rot_path)
        for i in range(180):
            hist.store_string(f"entry-{i:04d}-" + "x" * 400)
        self.assertLessEqual(rot_path.stat().st_size, _MAX_HISTORY_BYTES)
        self.assertEqual(stat.S_IMODE(rot_path.stat().st_mode), 0o600)
        loaded = hist.load_history_strings()
        self.assertTrue(loaded and loaded[0].startswith("entry-0179-"))

    def test_p1_2_private_taint_across_turns_memory_and_task_mutations(self) -> None:
        with open_session(self.profile) as session:
            session.local("/task add synthetic-tag")
            bot = _stub(
                ToolCall("task_update", {"task_id": "T1", "status": "done"}),
                ToolCall("web_search", {"query": "synthetic-tag"}),
                Answer("Поиск отклонён."),
            )
            res = run_task("Проверь статус", session, bot)
            self.assertEqual(res.status, "ok")
            self.net.assert_not_called()

        # /resume preserves private taint (in same & new session), while /new clears it cleanly.
        Path("doc.txt").write_text("resume-secret-tag\n", encoding="utf-8")
        with open_session(self.profile, chat=True) as session:
            t1 = run_task(
                "прочитай doc.txt",
                session,
                _stub(
                    ToolCall("file_read", {"path": "doc.txt"}),
                    Answer("В файле resume-secret-tag."),
                ),
            )
            self.assertEqual(t1.status, "ok")
            assert session.archive is not None
            saved_id = session.archive.id

            # Same-session /resume must still guard web_search.
            session.local(f"/resume {saved_id}")
            run_task(
                "поищи это",
                session,
                _stub(ToolCall("web_search", {"query": "resume-secret-tag"}), Answer("Отклонено.")),
            )
            self.net.assert_not_called()

            # /new resets privacy taint cleanly when memory is empty.
            session.reset()
            ok_fresh = run_task(
                "открытый вопрос",
                session,
                _stub(ToolCall("web_search", {"query": "open topic"}), Answer("Ответ [1]")),
            )
            self.assertEqual(ok_fresh.status, "ok")
            self.net.assert_called_once()

        # New session after restart with /resume must also guard web_search.
        self.net.reset_mock()
        with open_session(self.profile, chat=True) as reopened:
            reopened.local(f"/resume {saved_id}")
            run_task(
                "поищи это",
                reopened,
                _stub(ToolCall("web_search", {"query": "resume-secret-tag"}), Answer("Отклонено.")),
            )
            self.net.assert_not_called()

    def test_report_guard_avoids_retries_when_unasked_or_without_capacity(self) -> None:
        claim = "Отчёт сохранён в report.md."
        for prompt, answer, callback, steps, expected in (
            ("Прочитай report.md", claim, True, 5, claim),
            ("Не записывай report.md", claim, True, 5, claim),
            ("Сохрани report.md", claim, False, 5, "Файл не записан."),
            ("Сохрани report.md", claim, True, 2, "Файл не записан."),
        ):
            with self.subTest(prompt=prompt, steps=steps):
                profile = replace(
                    self.profile, limits=replace(self.profile.limits, max_steps=steps)
                )
                model = _stub(Answer(answer))
                approve = Mock(return_value=True)
                with open_session(profile) as session:
                    result = run_task(prompt, session, model, approve=approve if callback else None)
                self.assertEqual(result.answer, expected)
                self.assertEqual(model.complete.call_count, 1)
                approve.assert_not_called()
                self.assertFalse(Path("report.md").exists())

    def test_report_write_retry_ignores_negation_word_and_respects_user_refusal(self) -> None:
        # Answer containing "не" without any successful file_write still triggers retry.
        save = ToolCall("file_write", {"path": "report.md", "content": "# Отчёт\nБез аномалий.\n"})
        model = _stub(
            Answer("Отчёт готов: в марте не было возвратов."),
            save,
            Answer("Готово, отчёт сохранён."),
        )
        approve = Mock(return_value=True)
        with open_session(self.profile) as session:
            result = run_task("Сохрани отчёт в report.md", session, model, approve=approve)
        self.assertEqual(result.status, "ok")
        self.assertEqual(model.complete.call_count, 3)
        approve.assert_called_once()
        self.assertTrue(Path("report.md").exists())

        # Explicit user refusal blocks retry even when final answer has no "не".
        model_refused = _stub(
            ToolCall("file_write", {"path": "other.md", "content": "# Отчёт\n"}),
            Answer("Понял, продолжаю."),
        )
        refuse = Mock(return_value=False)
        with open_session(self.profile) as session:
            res_refused = run_task(
                "Сохрани отчёт в other.md", session, model_refused, approve=refuse
            )
        self.assertEqual(res_refused.status, "ok")
        self.assertEqual(model_refused.complete.call_count, 2)
        refuse.assert_called_once()
        self.assertFalse(Path("other.md").exists())

    def test_report_guard_accepts_any_successful_file_tool(self) -> None:
        # 1. file_patch updating an existing .md file.
        Path("n.md").write_text("старый текст\n", encoding="utf-8")
        patch_call = ToolCall(
            "file_patch", {"path": "n.md", "old_text": "старый", "new_text": "новый"}
        )
        with open_session(self.profile) as session:
            res_patch = run_task(
                "Сохрани правку в n.md",
                session,
                _stub(patch_call, Answer("Изменения сохранены.")),
                approve=Mock(return_value=True),
            )
        self.assertEqual(res_patch.status, "ok")
        self.assertEqual(res_patch.answer, "Изменения сохранены.")
        self.assertIn("новый текст", Path("n.md").read_text(encoding="utf-8"))

        # 2. table_write creating a Markdown table .md file.
        table_call = ToolCall(
            "table_write",
            {"path": "summary.md", "format": "md", "mode": "create", "data": "k,v\nA,1\n"},
        )
        with open_session(self.profile) as session:
            res_table = run_task(
                "Сохрани таблицу в summary.md",
                session,
                _stub(table_call, Answer("Таблица сохранена.")),
                approve=Mock(return_value=True),
            )
        self.assertEqual(res_table.status, "ok")
        self.assertEqual(res_table.answer, "Таблица сохранена.")
        self.assertTrue(Path("summary.md").exists())

        # 3. image_render saving a PNG when user prompt mentions markdown + save.
        render_call = ToolCall(
            "image_render",
            {
                "path": "card.png",
                "spec": json.dumps(
                    {
                        "width": 200,
                        "height": 120,
                        "layers": [{"type": "text", "x": 10, "y": 40, "text": "OK"}],
                    }
                ),
            },
        )
        with (
            patch("agent.graphics.render_png", return_value=b"\x89PNG\r\n\x1a\nok"),
            open_session(self.profile) as session,
        ):
            res_img = run_task(
                "Сохрани карточку из markdown",
                session,
                _stub(render_call, Answer("Карточка сохранена.")),
                approve=Mock(return_value=True),
            )
        self.assertEqual(res_img.status, "ok")
        self.assertEqual(res_img.answer, "Карточка сохранена.")
        self.assertTrue(Path("card.png").exists())

    def test_tool_call_limit_checked_before_confirmation(self) -> None:
        # With max_tool_calls=1 and a non-mutating batch [calculate, web_search] when
        # web_search requires confirmation (e.g. user memory exists or confirm_tools),
        # the second call exceeds the limit and must NOT prompt confirm().
        profile = replace(
            self.profile,
            limits=replace(self.profile.limits, max_tool_calls=1, max_steps=4),
        )
        batch = ToolBatch(
            (
                ToolCall("calculate", {"expression": "2+2"}, "c1"),
                ToolCall("web_search", {"query": "python"}, "c2"),
            )
        )
        model = _stub(batch, Answer("Итого 4."))
        approve = Mock(return_value=True)
        with open_session(profile) as session:
            session.local("/remember user люблю короткие ответы")
            result = run_task("посчитай и поищи", session, model, approve=approve)
        self.assertEqual(result.status, "ok")
        approve.assert_not_called()
        self.net.assert_not_called()
        self.assertEqual(result.tool_calls, 1)

    def test_unverified_numeric_answer_after_explicit_reread_is_withheld(self) -> None:
        stale = Answer("По старым данным 12345.")
        for first in (stale, ToolCall("table_read", {"path": "other.csv"})):
            Path("other.csv").write_text("team,n\nB,3\n", encoding="utf-8")
            model = _stub(first, stale, stale)
            with open_session(self.profile) as session:
                result = run_task("Перечитай data.csv и дай сумму.", session, model)
            self.assertNotIn("12345", result.answer or "")
            self.assertIn("перечитать", result.answer or "")
            self.assertLessEqual(model.complete.call_count, 3)

    def test_average_includes_total_of_same_numeric_rows_only(self) -> None:
        Path("data.csv").write_text("team,n\nA,0.1\nA,0.2\nA,invalid\nA,\nB,42\n", encoding="utf-8")
        args = {"path": "data.csv", "agg_op": "avg", "agg_col": "n"}
        result = self.tables.table_aggregate(
            {**args, "filter_col": "team", "filter_op": "eq", "filter_value": "A"}, 2
        )
        self.assertIn("| avg(n) | 0.15 | 2 из 4 |", result)
        self.assertIn("| sum(n) | 0.3 | 2 из 4 |", result)
        self.assertIn("пустых: 1", result)
        self.assertIn("нечисловых (пропущено): 1", result)
        grouped = self.tables.table_aggregate({**args, "group_by": "team"}, 2)
        self.assertIn("| A | 0.15 |", grouped)
        self.assertNotIn("sum(n)", grouped)
        Path("data.csv").write_text("team,n\nA,нет\n", encoding="utf-8")
        empty = self.tables.table_aggregate(args, 2)
        self.assertIn("| avg(n) | — |", empty)
        self.assertNotIn("sum(n)", empty)
        Path("data.csv").write_text("team,n\nA,-2\nA,2\n", encoding="utf-8")
        self.assertIn("| sum(n) | 0 | 2 |", self.tables.table_aggregate(args, 2))

    def test_p1_3_table_limits_and_wide_rows_stop_aggregation(self) -> None:
        # 10000 rows -> OK; 10001 rows -> stopped with ActionError.
        Path("exact.csv").write_text("k,n\n" + "x,1\n" * 10000, encoding="utf-8")
        ok = self.tables.table_aggregate({"path": "exact.csv", "agg_col": "n", "agg_op": "sum"}, 2)
        self.assertNotIsInstance(ok, ActionError)
        self.assertIn("| sum(n) | 10000 | 10000 |", ok)

        Path("over.csv").write_text("k,n\n" + "x,1\n" * 10001, encoding="utf-8")
        stopped = self.tables.table_aggregate(
            {"path": "over.csv", "agg_col": "n", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(stopped, ActionError)
        self.assertNotIn("10000 из 10000", stopped)

        # 101 columns -> stopped.
        hdr = ",".join(f"c{i}" for i in range(101))
        vals = ",".join("1" for _ in range(101))
        Path("wide_cols.csv").write_text(f"{hdr}\n{vals}\n", encoding="utf-8")
        col_err = self.tables.table_aggregate(
            {"path": "wide_cols.csv", "agg_col": "c0", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(col_err, ActionError)

        # Row wider than header -> stopped.
        Path("ragged.csv").write_text("a,b\n1,2,3\n", encoding="utf-8")
        rag_err = self.tables.table_aggregate(
            {"path": "ragged.csv", "agg_col": "a", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(rag_err, ActionError)

    def test_p1_4_currency_mismatch_skipped_rows_ambiguous_headers_and_xlsx_formulas(self) -> None:
        self.assertEqual(parse_numeric("$100")[1], "USD")
        self.assertEqual(parse_numeric("100 ₽")[1], "RUB")

        # Mixed currencies rejected.
        Path("mixed.csv").write_text("item,price\nA,$100\nB,100 ₽\n", encoding="utf-8")
        mix_err = self.tables.table_aggregate(
            {"path": "mixed.csv", "agg_col": "price", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(mix_err, ActionError)
        self.assertIn("Несовместимые валюты", mix_err)

        # Non-numeric rows explicitly reported.
        Path("dirty.csv").write_text("n\n100\nнет данных\n50\n", encoding="utf-8")
        dirty = self.tables.table_aggregate(
            {"path": "dirty.csv", "agg_col": "n", "agg_op": "sum"}, 2
        )
        self.assertIn("нечисловых (пропущено): 1", dirty)
        self.assertIn("2 из 3", dirty)

        # Duplicate case-colliding headers rejected.
        Path("dup.csv").write_text("Price,price\n1,99\n", encoding="utf-8")
        dup = self.tables.table_aggregate(
            {"path": "dup.csv", "agg_col": "price", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(dup, ActionError)
        self.assertIn("Неоднозначное имя колонки", dup)

        # XLSX formulas: missing cached <v> stops aggregation; cached <v> warns clearly.
        Path("f_missing.xlsx").write_bytes(_build_formula_xlsx(cached=None))
        f_err = self.tables.table_aggregate(
            {"path": "f_missing.xlsx", "agg_col": "Amount", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(f_err, ActionError)
        self.assertIn("формулы XLSX без сохранённого", f_err)

        Path("f_cached.xlsx").write_bytes(_build_formula_xlsx(cached="12"))
        f_ok = self.tables.table_aggregate(
            {"path": "f_cached.xlsx", "agg_col": "Amount", "agg_op": "sum"}, 2
        )
        self.assertNotIsInstance(f_ok, ActionError)
        self.assertIn("| sum(Amount) | 42 | 2 |", f_ok)
        self.assertIn("кэшированные значения", f_ok)

        # XLSX missing formula <v> in filter_col or group_by must also stop aggregation!
        filter_sheet = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            b"<sheetData>"
            b'<row r="1"><c r="A1" t="inlineStr"><is><t>flag</t></is></c>'
            b'<c r="B1" t="inlineStr"><is><t>amount</t></is></c></row>'
            b'<row r="2"><c r="A2"><v>1</v></c><c r="B2"><v>30</v></c></row>'
            b'<row r="3"><c r="A3"><f>2-1</f></c><c r="B3"><v>12</v></c></row>'
            b"</sheetData></worksheet>"
        )
        wb_xml = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            b'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            b'<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
        )
        rels_xml = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            b'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
            b'2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/workbook.xml", wb_xml)
            zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
            zf.writestr("xl/worksheets/sheet1.xml", filter_sheet)
        Path("f_filter.xlsx").write_bytes(buf.getvalue())
        f_filt_err = self.tables.table_aggregate(
            {
                "path": "f_filter.xlsx",
                "filter_col": "flag",
                "filter_op": "eq",
                "filter_value": "1",
                "agg_col": "amount",
                "agg_op": "sum",
            },
            2,
        )
        self.assertIsInstance(f_filt_err, ActionError)
        self.assertIn("flag", f_filt_err)
        f_grp_err = self.tables.table_aggregate(
            {"path": "f_filter.xlsx", "group_by": "flag", "agg_col": "amount", "agg_op": "sum"}, 2
        )
        self.assertIsInstance(f_grp_err, ActionError)
        self.assertIn("flag", f_grp_err)

    def test_p1_5_table_write_append_schema_delimiter_and_new_header(self) -> None:
        # Named JSON dicts align to existing column order & preserve semicolon delimiter.
        Path("semi.csv").write_text("item;qty\nA;42\n", encoding="utf-8")
        ok = self.tables.table_write(
            {"path": "semi.csv", "mode": "append", "data": json.dumps([{"qty": 7, "item": "B"}])},
            2,
        )
        self.assertNotIsInstance(ok, ActionError)
        self.assertEqual(Path("semi.csv").read_text(encoding="utf-8"), "item;qty\nA;42\nB;7\n")

        # Unknown column rejected before writing.
        bad = self.tables.table_write(
            {"path": "semi.csv", "mode": "append", "data": json.dumps([{"other": 1}])}, 2
        )
        self.assertIsInstance(bad, ActionError)
        self.assertEqual(Path("semi.csv").read_text(encoding="utf-8"), "item;qty\nA;42\nB;7\n")

        # Appending to a brand-new CSV includes header row.
        new_res = self.tables.table_write(
            {"path": "brand_new.csv", "mode": "append", "data": json.dumps([{"a": 1, "b": 2}])}, 2
        )
        self.assertNotIsInstance(new_res, ActionError)
        self.assertEqual(Path("brand_new.csv").read_text(encoding="utf-8"), "a,b\n1,2\n")

        # Wide CSV rows & >10000 CSV rows must be rejected before writing (create and append).
        wide_res = self.tables.table_write(
            {"path": "lossy.csv", "mode": "create", "data": "qty,item\n1,2,3\n"}, 2
        )
        self.assertIsInstance(wide_res, ActionError)
        self.assertFalse(Path("lossy.csv").exists())

        wide_app = self.tables.table_write(
            {"path": "brand_new.csv", "mode": "append", "data": "a,b\n3,4,5\n"}, 2
        )
        self.assertIsInstance(wide_app, ActionError)
        self.assertEqual(Path("brand_new.csv").read_text(encoding="utf-8"), "a,b\n1,2\n")

        over_res = self.tables.table_write(
            {"path": "too_many.csv", "mode": "create", "data": "k,n\n" + "x,1\n" * 10001}, 2
        )
        self.assertIsInstance(over_res, ActionError)
        self.assertFalse(Path("too_many.csv").exists())

    def test_p1_6_permissions_preserved_and_concurrent_create_append_safe(self) -> None:
        path = Path("secret_mode.txt")
        path.write_text("base\n", encoding="utf-8")
        path.chmod(0o600)
        old_umask = os.umask(0o022)
        try:
            self.fs.write_text(path.name, "more\n", mode="append")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.fs.patch_text(path.name, "base", "BASE")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.fs.write_text(path.name, "final\n", mode="overwrite")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        finally:
            os.umask(old_umask)

        # Two concurrent appends preserve both lines.
        Path("conc.txt").write_text("start\n", encoding="utf-8")
        barrier = threading.Barrier(2, timeout=2)

        def do_append(tag: str) -> None:
            barrier.wait()
            self.fs.write_text("conc.txt", tag + "\n", mode="append")

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(do_append, ("alpha", "beta")))
        text = Path("conc.txt").read_text(encoding="utf-8")
        self.assertIn("alpha", text)
        self.assertIn("beta", text)

    def test_mutations_require_valid_siblings_and_capacity_before_approval(self) -> None:
        write = ToolCall("file_write", {"path": "a.txt", "content": "a"})
        second = ToolCall("file_write", {"path": "b.txt", "content": "b"})
        bad = ToolCall("file_write", {"path": "b.txt"})
        approve = Mock(return_value=True)
        for sibling, limit, budget, status in (
            (bad, 2, Budget(4, 2), "ok"),
            (second, 2, Budget(4, 1), "budget_limit"),
            (second, 1, Budget(4, 2), "ok"),
            (second, 2, Budget(1, 2), "budget_limit"),
        ):
            profile = replace(
                self.profile, limits=replace(self.profile.limits, max_tool_calls=limit)
            )
            with self.subTest(sibling=sibling, limit=limit), open_session(profile) as session:
                result = run_task(
                    "запиши",
                    session,
                    _stub(ToolBatch((write, sibling)), Answer("Готово")),
                    approve=approve,
                    budget=budget,
                )
                self.assertEqual((result.status, result.tool_calls), (status, 0))
                if status == "ok":
                    self.assertIn("Невыполненные изменения", result.answer or "")
                approve.assert_not_called()
                self.assertFalse(Path("a.txt").exists())
                self.assertFalse(Path("b.txt").exists())
        with open_session(self.profile) as session:
            res = run_task("запиши", session, _stub(bad, Answer("Готово")), approve=approve)
            self.assertIn("file_write b.txt", res.answer or "")
            res = run_task(
                "исправь", session, _stub(bad, second, Answer("Готово")), approve=approve
            )
            self.assertEqual(res.answer, "Готово")
            self.assertEqual(Path("b.txt").read_text(), "b")

    def test_no_mutation_in_final_only_even_after_output_limit(self) -> None:
        write = ToolCall("file_write", {"path": "late.txt", "content": "bad"})
        approve = Mock(return_value=True)
        for initial in (
            ToolCall("calculate", {"expression": "1+1"}),
            ModelResponse(None, finish_reason="length"),
        ):
            profile = replace(self.profile, limits=replace(self.profile.limits, max_steps=2))
            with open_session(profile) as session:
                bot = Mock()
                bot.complete.side_effect = [initial, write]
                result = run_task("запиши", session, bot, approve=approve)
                self.assertTrue(bot.complete.call_args.args[0].final_only)
                self.assertEqual(result.status, "forbidden_tool")
                self.assertFalse(Path("late.txt").exists())
                approve.assert_not_called()

    def test_declined_report_cannot_switch_writer_until_next_turn(self) -> None:
        write = ToolCall("file_write", {"path": "report.md", "content": "Итого 58"})
        table = ToolCall("table_write", {"path": "./report.md", "data": '[{"Итого":58}]'})
        other = ToolCall("table_write", {"path": "other.md", "data": '[{"Итого":58}]'})
        with open_session(self.profile, chat=True) as session:
            prompts: list[str] = []

            def decide(call: ToolCall) -> bool | Deny:
                prompts.append(str(call.arguments["path"]))
                return Deny() if len(prompts) == 1 else True

            bot = _stub(write, table, other, Answer("Только второй отчёт."))
            result = run_task("Создай два отчёта", session, bot, approve=decide)
            self.assertEqual(prompts, ["report.md", "other.md"])
            self.assertEqual(result.status, "ok")
            self.assertFalse(Path("report.md").exists())
            self.assertTrue(Path("other.md").exists())
            again = run_task(
                "Сохрани report.md", session, _stub(write, Answer("Записан.")), approve=decide
            )
            self.assertEqual(again.status, "ok")
            self.assertEqual(prompts[-1], "report.md")
            self.assertEqual(Path("report.md").read_text().strip(), "Итого 58")

    def test_declining_a_path_in_batch_blocks_unconfirmed_alternate_writer(self) -> None:
        profile = replace(self.profile, confirm_tools=frozenset({"file_write"}))
        batch = ToolBatch(
            (
                ToolCall("file_write", {"path": "docs//report.md", "content": "x"}),
                ToolCall("table_write", {"path": "docs/report.md", "data": '[{"Итого":58}]'}),
            )
        )
        with open_session(profile, chat=True) as session:
            run_task(
                "Сделай отчёт", session, _stub(batch, Answer("Отменено")), approve=lambda _: Deny()
            )
        self.assertFalse(Path("docs/report.md").exists())

    def test_p1_7_action_error_batch_prevalidation_and_mutation_notice_on_failure(self) -> None:
        Path("exists.txt").write_text("keep", encoding="utf-8")
        errors_seen: list[bool] = []
        events = TaskEvents(on_tool_done=lambda _c, _ms, err: errors_seen.append(err))
        with open_session(self.profile) as session:
            bot = _stub(
                ToolCall("file_write", {"path": "exists.txt", "content": "overwrite"}),
                Answer("Готово"),
            )
            failed_res = run_task("создай", session, bot, approve=lambda _: True, events=events)
            self.assertEqual(errors_seen, [True])
            self.assertEqual(Path("exists.txt").read_text(), "keep")
            self.assertEqual(failed_res.status, "ok")
            self.assertIn("Невыполненные изменения:", failed_res.answer or "")
            self.assertIn("file_write exists.txt", failed_res.answer or "")

            # Valid self-correction resolves the earlier failed write -> no failure notice.
            bot_fix = _stub(
                ToolCall("file_write", {"path": "exists.txt", "content": "updated"}),
                ToolCall(
                    "file_write",
                    {"path": "exists.txt", "mode": "overwrite", "content": "updated"},
                ),
                Answer("Обновил файл."),
            )
            fixed_res = run_task("обнови", session, bot_fix, approve=lambda _: True)
            self.assertEqual(fixed_res.status, "ok")
            self.assertEqual(Path("exists.txt").read_text(), "updated")
            self.assertEqual(fixed_res.answer, "Обновил файл.")

            # Self-correcting an invalid external (~/) or repeated-root path clears stale failure.
            root_name = Path.cwd().name
            for bad_path in ("~/outside/dir/report.md", f"{root_name}/report.md"):
                if Path("report.md").exists():
                    Path("report.md").unlink()
                bot_path_fix = _stub(
                    ToolCall("file_write", {"path": bad_path, "content": "ok body"}),
                    ToolCall("file_write", {"path": "report.md", "content": "ok body"}),
                    Answer("Сохранил отчёт."),
                )
                path_res = run_task("сохрани", session, bot_path_fix, approve=lambda _: True)
                self.assertEqual(path_res.status, "ok")
                self.assertEqual(Path("report.md").read_text(), "ok body")
                self.assertEqual(path_res.answer, "Сохранил отчёт.")

            # Unrelated failed write to a different file still surfaces in Невыполненные изменения.
            Path("report.md").unlink()
            bot_mixed = _stub(
                ToolCall("file_write", {"path": "~/outside/other.md", "content": "other"}),
                ToolCall("file_write", {"path": "report.md", "content": "ok body"}),
                Answer("Сохранил отчёт."),
            )
            mixed_res = run_task("сохрани", session, bot_mixed, approve=lambda _: True)
            self.assertIn("Невыполненные изменения:", mixed_res.answer or "")
            self.assertIn("other.md", mixed_res.answer or "")

            # User soft decline does not trigger failed-mutation warning.
            bot_decline = _stub(
                ToolCall("file_write", {"path": "declined.txt", "content": "x"}),
                Answer("Хорошо, не записываю."),
            )
            dec_res = run_task(
                "запиши",
                session,
                bot_decline,
                approve=lambda _: Deny("Пользователь отклонил.", terminal=False),
            )
            self.assertEqual(dec_res.status, "ok")
            self.assertEqual(dec_res.answer, "Хорошо, не записываю.")
            self.assertFalse(Path("declined.txt").exists())

            # Invalid sibling in batch prevents earlier write.
            bad_batch = ToolBatch(
                (
                    ToolCall("file_write", {"path": "never.txt", "content": "x"}),
                    ToolCall("unknown_tool_xyz", {}),
                )
            )
            res = run_task(
                "пакет", session, _stub(bad_batch, Answer("пакет отменён")), approve=lambda _: True
            )
            self.assertEqual(res.status, "ok")
            self.assertFalse(Path("never.txt").exists())

        # Chat prints completed mutations if a later model step fails.
        out = io.StringIO()
        no_conf = replace(self.profile, confirm_tools=frozenset())
        with open_session(no_conf, chat=True) as session:
            bot = _stub(
                ToolCall("file_write", {"path": "written.txt", "content": "saved"}),
                ProviderFailure("provider_error"),
            )
            with (
                patch("sys.stdin", io.StringIO("создай\n/exit\n")),
                patch("agent.chat._build_provider", return_value=bot),
                contextlib.redirect_stdout(out),
            ):
                chat_loop(session, _ERRORS)
            self.assertTrue(Path("written.txt").exists())
            self.assertIn("до сбоя уже выполнены изменения", out.getvalue())

    def test_p2_9_to_14_tasks_previews_hardlinks_logs_and_commands(self) -> None:
        # P2 #9: Monotonic task IDs, duplicate ID rejection, and task_delete in confirm_tools.
        self.assertIn("task_delete", self.profile.confirm_tools)
        tasks = Tasks("mono")
        t1 = tasks.add_item("Первая", for_tool=False)[0]
        assert t1 is not None
        tasks.delete_item(t1.ident, for_tool=False)
        t2 = tasks.add_item("Вторая", for_tool=False)[0]
        assert t2 is not None
        self.assertEqual((t1.ident, t2.ident), ("T1", "T2"))
        tasks.file.write_text(
            "# Задачи\n\n- [ ] T1 [normal] Раз\n- [ ] T1 [normal] Два\n", encoding="utf-8"
        )
        with self.assertRaises(MemoryErrorLocal):
            tasks.delete_item("T1", for_tool=False)

        # P2 #10: Unambiguous previews for web_search and clipped file_write/file_patch.
        self.assertNotEqual(
            format_approval_preview(ToolCall("web_search", {"query": "a" * 210 + "x"})),
            format_approval_preview(ToolCall("web_search", {"query": "a" * 210 + "y"})),
        )
        self.assertNotEqual(
            format_approval_preview(
                ToolCall("file_write", {"path": "a.txt", "content": "a" * 130 + "x"})
            ),
            format_approval_preview(
                ToolCall("file_write", {"path": "a.txt", "content": "a" * 130 + "y"})
            ),
        )
        full_preview = "".join(
            item[1]
            for item in format_approval_preview(
                ToolCall("file_write", {"path": "a.txt", "content": "a" * 130 + "END"}), full=True
            )
        )
        self.assertIn("END", full_preview)

        # P2 #11: read_builtin_text tolerates hardlinks (uv tool install .), smith_main sets log.
        orig = self.base / "res.toml"
        orig.write_text("ok = true\n", encoding="utf-8")
        link = self.base / "res_hard.toml"
        os.link(orig, link)
        self.assertEqual(read_builtin_text(orig, 1024), "ok = true\n")
        out = io.StringIO()
        with (
            patch.dict(os.environ, {"XDG_STATE_HOME": str(self.base / "xdg")}, clear=False),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(smith_main(["--demo", "--json", "1000 - 15%"]), 0)
            self.assertEqual(json.loads(out.getvalue())["answer"], "850")
            self.assertTrue((self.base / "xdg/agents-development/logs/agent.jsonl").exists())

        # P2 #12: Existing parent dir mode preserved.
        existing = self.work / "shared_logs"
        existing.mkdir()
        existing.chmod(0o755)
        with patch.dict(os.environ, {"AGENT_LOG_PATH": str(existing / "a.jsonl")}):
            with logging_session(True):
                LOG.info("ping")
        self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o755)

        # P2 #13 & #14: Command parsing + JSON / local references pass cleanly without false errors.
        with open_session(self.profile, chat=True) as session:
            session.remember("Q", "tab-forget-marker")
            session.local("/remember tab-forget-marker")
            session.local("/FORGET\tM1")
            self.assertNotIn("tab-forget-marker", str(session.request("X").messages))
            res_json = run_task("Верни JSON", session, _stub(Answer("[1]")))
            self.assertEqual(res_json.answer, "[1]")
            res_local = run_task("Сделай вывод", session, _stub(Answer("Смотри пункт [1] выше.")))
            self.assertEqual(res_local.answer, "Смотри пункт [1] выше.")
            res_seq = run_task(
                "Сделай вывод",
                session,
                _stub(Answer("См. приложения [1] и [2] в документе.")),
            )
            self.assertEqual(res_seq.answer, "См. приложения [1] и [2] в документе.")

    def test_p3_15_and_16_calculator_docx_markdown_and_model_settings(self) -> None:
        # P3 #15: Nested parentheses, percentages, DOCX contiguous tables, narrow markdown width.
        self.assertEqual(calculate({"expression": "((12+3)*2)"}, 1), "30")
        self.assertEqual(calculate({"expression": "((((1+1))))"}, 1), "2")
        self.assertEqual(calculate({"expression": "10 + 15%"}, 1), "11.5")
        self.assertEqual(calculate({"expression": "10 + (15%)"}, 1), "10.15")
        with self.assertRaises(InvalidArguments):
            calculate({"expression": "(" * 20 + "1" + ")" * 20}, 1)

        # DOCX table rows have no blank lines between them.
        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xml = (
            f'<?xml version="1.0"?><w:document xmlns:w="{ns}"><w:body><w:tbl>'
            "<w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc></w:tr>"
            "<w:tr><w:tc><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc></w:tr>"
            "</w:tbl></w:body></w:document>"
        ).encode()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", xml)
        Path("tbl.docx").write_bytes(buf.getvalue())
        docx_out = self.fs.file_read({"path": "tbl.docx"}, 2)
        self.assertIn("| A |\n2: | --- |\n3: | 1 |", docx_out)

        # Narrow terminal width=30 does not blow up to 44 columns.
        narrow_md = "# Заголовок\n\n| A | B | C |\n| --- | --- | --- |\n| Раз | Два | Три |\n"
        rendered = "".join(item[1] for item in render_markdown(narrow_md, width=30))
        self.assertLessEqual(max(_display_width(ln) for ln in rendered.splitlines()), 30)

        # P3 #16: apply_model preserves stricter max_tokens; --model demo stays isolated.
        strict_prof = replace(self.profile, model=replace(self.profile.model, max_tokens=512))
        switched = apply_model(strict_prof, "alibaba")
        self.assertEqual(switched.model.max_tokens, 512)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--model", "demo", "--json", "12 * 7"]), 0)
        self.assertEqual(json.loads(out.getvalue())["answer"], "84")
        self.assertFalse((profile_path("agent") / "tasks.md").exists())


if __name__ == "__main__":
    unittest.main()
