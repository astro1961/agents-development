import io
import shutil
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import load_profile
from agent.files import Workspace
from agent.runtime import open_session
from agent.storage import isolated_home
from agent.tools import ActionError, InvalidArguments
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
