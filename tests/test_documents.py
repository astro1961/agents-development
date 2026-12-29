import io
import os
import shutil
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

from agent.chat import format_approval_preview
from agent.config import load_profile
from agent.core import run_task
from agent.files import Workspace
from agent.providers import Answer, ProviderFailure
from agent.runtime import open_session
from agent.storage import isolated_home
from agent.tools import ActionError, InvalidArguments, RejectedArguments, ToolCall
from evals.live_eval import make_minimal_pdf


class DocumentTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_home(tmp / "home"))
        self.root = tmp / "work"
        self.root.mkdir()
        self.ws = Workspace(self.root)
        self.profile = replace(load_profile(), workspace=self.root)
        for name in ("docs", "отчёты за май", "other"):
            (self.root / name).mkdir()
        (self.root / "docs/a.md").write_text("введение\n" + "a" * 275 + " Маяк 21")
        (self.root / "отчёты за май/b.txt").write_text("Маяк 42")
        (self.root / "other/secret.md").write_text("Маяк 124")
        (self.root / "docs/link").symlink_to(self.root / "other", target_is_directory=True)

    def test_multiple_folders_and_local_find(self) -> None:
        args = {"query": "Маяк", "folders": "docs; отчёты за май; ./docs"}
        found = self.ws.file_search(args, 3)
        self.assertEqual(found.count("docs/a.md:2:"), 1)
        self.assertIn("Маяк 21", found)
        self.assertIn("отчёты за май/b.txt:1: Маяк 42", found)
        self.assertNotIn("124", found)
        self.assertNotIn("b.txt", self.ws.file_search({**args, "ext": "md"}, 3))
        with open_session(self.profile, chat=True) as session:
            self.assertIn(
                "folders", next(s for s in session.tools if s.name == "file_search").parameters
            )
            self.assertEqual(session.local("/find docs; отчёты за май; ./docs -- Маяк"), found)
            self.assertEqual(session.history_size, 0)
            self.assertIn("запрещ", (session.local("/find ../ -- Маяк") or "").lower())

    def test_search_never_broadens_invalid_scope(self) -> None:
        for scope in ("docs;..", "docs;docs/link", "docs;.hidden", "/tmp", "docs;", ";"):
            with self.subTest(scope=scope), self.assertRaises(InvalidArguments):
                self.ws.file_search({"query": "Маяк", "folders": scope}, 2)
        with self.assertRaises(InvalidArguments):
            self.ws.file_search({"query": "Маяк", "path": "docs", "folders": "other"}, 2)
        missing = self.ws.file_search({"query": "Маяк", "folders": "docs;missing"}, 2)
        self.assertIsInstance(missing, ActionError)
        self.assertNotIn("Маяк 21", missing)

    def test_blank_model_filters_never_expand_to_all_files(self) -> None:
        for key, value in (("folders", "  "), ("path", ""), ("folders", None), ("ext", "")):
            with self.subTest(key=key), open_session(self.profile, chat=True) as chat:
                args: dict[str, Any] = {"query": "Маяк", key: value}
                model = Mock()
                model.complete.side_effect = [ToolCall("file_search", args), Answer("уточните")]
                with patch.object(Workspace, "_walk_entries", return_value=([], False)) as walk:
                    run_task("найди только в выбранных документах", chat, model)
                    walk.assert_not_called()
                self.assertIn(key, model.complete.call_args.args[0].messages[-1].content)

    def test_subfolder_removed_during_traversal_reports_partial_results(self) -> None:
        (self.root / "docs/removed").mkdir()
        real_open = os.open

        def disappear(path: str, *args: Any, **kwargs: Any) -> int:
            if path == "removed":
                raise FileNotFoundError
            return real_open(path, *args, **kwargs)

        with patch("agent.files.os.open", side_effect=disappear):
            result = self.ws.file_search({"query": "Маяк", "folders": "docs"}, 3)
        self.assertIn("Маяк 21", result)
        self.assertIn("ограничены", result)

    def test_search_docx_reports_the_same_line_as_read_and_skips_broken_files(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(
                "word/document.xml",
                (
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>Первая</w:t></w:r></w:p>"
                    "<w:p><w:r><w:t>Парус 82</w:t></w:r></w:p></w:body></w:document>"
                ).encode(),
            )
        (self.root / "docs/key.docx").write_bytes(buf.getvalue())
        (self.root / "docs/broken.docx").write_bytes(b"broken")
        result = self.ws.file_search({"query": "парус", "path": "docs"}, 2)
        self.assertIn("docs/key.docx:3: Парус 82", result)
        self.assertIn("пропущено: 1", result)
        self.assertIn("Парус 82", self.ws.file_read({"path": "docs/key.docx", "start_line": 3}, 2))

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext not installed")
    def test_search_pdf(self) -> None:
        (self.root / "docs/file.pdf").write_bytes(make_minimal_pdf("Revenue 1250"))
        result = self.ws.file_search({"query": "Revenue", "ext": ".pdf"}, 3)
        self.assertIn("docs/file.pdf:1: Revenue 1250", result)

    def test_docx_creation_preview_confirmation_and_recovery(self) -> None:
        content = "# Отчёт\n\n## Вывод\nКурс < 3 & Маяк"
        call = ToolCall("file_write", {"path": "docs/out.docx", "content": content})
        preview = "".join(item[1] for item in format_approval_preview(call, full=True))
        self.assertIn("DOCX", preview)
        self.assertIn("Курс < 3 & Маяк", preview)
        profile = replace(self.profile, confirm_tools=frozenset())
        target = self.root / "docs/out.docx"
        with open_session(profile, chat=True) as chat:
            approve = Mock(return_value=False)
            model = Mock()
            model.complete.side_effect = [call, Answer("стоп")]
            run_task("создай", chat, model, approve=approve)
            approve.assert_called_once()
            self.assertFalse(target.exists())
            model.complete.side_effect = [call, ProviderFailure("timeout")]
            result = run_task("создай документ", chat, model, approve=lambda _: True)
            self.assertEqual(result.status, "timeout")
            self.assertTrue(target.exists())
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)
            with zipfile.ZipFile(target) as package:
                self.assertIsNone(package.testzip())
                for part in package.namelist():
                    ET.fromstring(package.read(part))
                self.assertIn("word/styles.xml", package.namelist())
            self.assertIn("## Вывод", self.ws.file_read({"path": "docs/out.docx"}, 3))
            self.assertIn(
                "Курс < 3 & Маяк", self.ws.file_search({"query": "курс", "ext": "docx"}, 3)
            )
        with open_session(profile, chat=True) as fresh:
            self.assertIn("out.docx", fresh.local("/resume") or "")
            model.complete.side_effect = [call, Answer("готово")]
            self.assertEqual(run_task("дальше", fresh, model, approve=approve).tool_calls, 0)
            approve.assert_called_once()

    def test_docx_never_overwrites_or_encodes_invalid_data(self) -> None:
        path = self.root / "docs/out.docx"
        for bad in ("bad\x01text", "token=synthetic_marker"):
            with self.assertRaises(RejectedArguments):
                self.ws.file_write({"path": "docs/out.docx", "content": bad}, 1)
        self.assertFalse(path.exists())
        path.write_bytes(b"original")
        for mode in ("create", "append", "overwrite"):
            response = self.ws.file_write(
                {"path": "docs/out.docx", "mode": mode, "content": "hello"}, 1
            )
            self.assertIsInstance(response, ActionError)
            self.assertEqual(path.read_bytes(), b"original")
