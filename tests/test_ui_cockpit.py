"""Exercise the real prompt-toolkit renderer and keyboard processor offline."""

import asyncio
import base64
import os
import shutil
import threading
import unittest
from collections.abc import Callable
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import ColorDepth, DummyOutput
from prompt_toolkit.utils import get_cwidth

from agent.chat import COMMANDS, Stats, _ChatApp
from agent.cli import _ERRORS, _is_chat_invocation
from agent.config import load_profile
from agent.guard import Deny
from agent.llm import OpenAICompatibleProvider
from agent.markdown import render_markdown
from agent.providers import Answer, EmptyCompletion, ModelResponse, Turn
from agent.runtime import open_session
from agent.tools import ToolCall
from agent.ui.completer import SmithCompleter
from agent.ui.layout import Cockpit
from agent.ui.state import AssistantItem


class Terminal(DummyOutput):
    width = 140

    def get_size(self) -> Size:
        return Size(rows=30, columns=self.width)


class CockpitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        base = Path(self.enterContext(TemporaryDirectory()))
        self.root = base / "work"
        self.root.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {"HOME": str(base), "AGENT_HOME": str(base / "state"), "NO_COLOR": "1"},
                clear=True,
            )
        )
        profile = replace(load_profile(), workspace=self.root)
        self.session = self.enterContext(open_session(profile, chat=True))
        self.pipe = self.enterContext(create_pipe_input())
        self.term = Terminal()
        self.ui = Cockpit(self.session, dict(COMMANDS), input=self.pipe, output=self.term)
        self.addCleanup(self.ui.executor.shutdown)
        self.lines: list[str] = []

        def process(line: str) -> None:
            self.lines.append(line)

        self.ui.handler = process

    async def asyncSetUp(self) -> None:
        self.running = asyncio.create_task(self.ui.app.run_async(set_exception_handler=False))
        await self.wait_for(lambda: self.ui.app.is_running and "Agent Smith" in self.screen())

    async def asyncTearDown(self) -> None:
        self.ui.cancelled.set()
        if self.ui.modal:
            self.ui.modal.done.set()
        if self.ui.app.is_running:
            self.ui.app.exit(result=0)
        await asyncio.wait_for(self.running, timeout=3)

    def screen(self) -> str:
        screen = self.ui.app.renderer.last_rendered_screen
        if not screen:
            return ""
        return "\n".join(
            "".join(row[i].char for i in sorted(row))
            for _, row in sorted(screen.data_buffer.items())
        )

    async def wait_for(self, predicate: Callable[[], bool]) -> None:
        async with asyncio.timeout(4):
            while not predicate():
                if self.running.done():
                    self.fail(f"Unexpected exit: {self.running.result()}")
                await asyncio.sleep(0.01)

    async def test_responsive_status_bar_unified_think_scroll_and_multiline(self) -> None:
        self.assertEqual(self.ui.app.color_depth, ColorDepth.DEPTH_1_BIT)
        self.assertNotIn("ИНСПЕКТОР", self.screen())
        self.assertNotIn("Ctrl+C", self.screen())
        self.ui.refresh()
        for width in (45, 60, 95, 140):
            self.term.width = width
            self.ui.invalidate()
            await self.wait_for(
                lambda: (
                    "Готов" in self.screen()
                    and "История 0%" in self.screen()
                    and get_cwidth(self.screen().splitlines()[0].rstrip()) == self.term.width - 1
                )
            )
            self.assertIn("Чем помочь?", self.screen())
            self.assertIn("/ Команды", self.screen())
            self.assertIn("Ctrl+O Скрыть шаги", self.screen())
        self.assertIn("✦ Agent Smith", self.screen().splitlines()[0])
        self.assertIn("~/work", self.screen().splitlines()[0])
        self.assertIn(self.ui.inspector.model, self.screen().splitlines()[-1])
        self.ui.emit_reasoning("контроль мысли")
        self.ui.show_tool(ToolCall("calculate", {}), 27, False)
        await self.wait_for(
            lambda: "calculate" in self.screen() and "контроль мысли" in self.screen()
        )
        # Single Ctrl+O hides both thoughts and tool step details.
        self.pipe.send_text("\x0f")
        await self.wait_for(
            lambda: "контроль мысли" not in self.screen() and "calculate" not in self.screen()
        )
        self.assertIn("1 шаг", self.screen())
        self.assertIn("Ctrl+O Показать шаги", self.screen())
        self.pipe.send_text("\x0f")
        await self.wait_for(
            lambda: "контроль мысли" in self.screen() and "calculate" in self.screen()
        )
        self.ui.notice("\n".join(f"строка-{n}" for n in range(60)))
        await self.wait_for(lambda: "строка-59" in self.screen())
        self.pipe.send_text("\x1b[5~")
        await self.wait_for(lambda: "строка-59" not in self.screen())
        self.pipe.send_text("строка\x1b\rещё\r")
        await self.wait_for(lambda: bool(self.lines))
        self.assertEqual(self.lines, ["строка\nещё"])

    async def test_completions_only_expose_allowed_workspace_metadata(self) -> None:
        data = self.root / "data"
        data.mkdir()
        for name in (".env", ".env.test", "private.key", "file.PEM", "report.csv", "other.txt"):
            (data / name).write_text("test")
        for ambiguous in (" notes.txt", "notes.txt ", "~notes.txt"):
            (self.root / ambiguous).write_text("test")
        (self.root / "link").symlink_to(data)
        (data / "testlink").symlink_to(data / "report.csv")
        (data / "second").hardlink_to(data / "other.txt")
        completer = SmithCompleter(
            {**COMMANDS, "/task": "задачи", "/view": "изображение"},
            self.ui.workspace,
            {"gemini": "Gemini"},
        )

        def results(text: str) -> list[str]:
            return [c.text for c in completer.get_completions(Document(text), CompleteEvent())]

        self.assertEqual(results("/mo"), ["/model"])
        self.assertEqual(results("привет /mo"), [])
        self.assertEqual(results("/task do"), ["done"])
        self.assertEqual(results("/model g"), ["gemini"])
        # '@' is reserved for future subagents and must not autocomplete workspace files.
        self.assertEqual(results("смотри @data/"), [])
        self.assertEqual(results("@"), [])
        # '/view ' completes only safe, unambiguous workspace entries.
        self.assertEqual(results("/view data/"), ["data/report.csv"])
        self.assertNotIn(" notes.txt", results("/view "))
        self.assertNotIn("~notes.txt", results("/view "))
        for blocked in ("../", "/", "data/../", "data/.", "link/", "data/private.key"):
            self.assertEqual(results("/view " + blocked), [])
        self.pipe.send_text("/view da")
        await self.wait_for(lambda: "data/report.csv" in self.screen() and "4 Б" in self.screen())
        self.pipe.send_text("\x15/mo")
        await self.wait_for(lambda: "/model" in self.screen())
        self.pipe.send_text("\t\r")
        await self.wait_for(lambda: self.ui.buffer.text == "/model")
        self.assertFalse(self.lines)

    async def test_diff_hotkeys_full_text_reprompt_and_cancel(self) -> None:
        answers: list[bool | Deny] = []
        call = ToolCall(
            "file_patch", dict(path="file.md", old_text="было", new_text="новое\n" * 15 + "конец")
        )

        def handler(line: str) -> None:
            answers.append(self.ui.approve(call))

        self.ui.handler = handler
        for key in ("y", "д", "\r", "n", "н", "\x1b"):
            self.pipe.send_text("patch\r")
            await self.wait_for(lambda: self.ui.modal is not None and "sha256:" in self.screen())
            self.assertIn("Сохранить изменения?", self.screen())
            self.assertIn("❯ 1. Сохранить", self.screen())
            self.assertIn("2. Отказаться", self.screen())
            self.assertIn("П Весь текст", self.screen())
            self.pipe.send_text("s")
            await self.wait_for(lambda: "Ответ не распознан" in self.screen())
            self.assertIn("- было", self.screen())
            self.pipe.send_text("f")
            await self.wait_for(lambda: "конец" in self.screen())
            self.pipe.send_text(key)
            await self.wait_for(lambda: not self.ui.busy and "Подтверждение" not in self.screen())
        self.assertEqual(answers[:3], [True, True, True])
        self.assertEqual(sum(isinstance(v, Deny) for v in answers[3:]), 3)
        # Arrow down selects the refusal and Enter confirms that choice.
        self.pipe.send_text("patch\r")
        await self.wait_for(lambda: self.ui.modal is not None)
        self.pipe.send_text("\x1b[B\r")
        await self.wait_for(lambda: not self.ui.busy and self.ui.modal is None)
        self.assertIsInstance(answers[-1], Deny)
        # Digit hotkey "1" approves directly.
        self.pipe.send_text("patch\r")
        await self.wait_for(lambda: self.ui.modal is not None)
        self.pipe.send_text("1")
        await self.wait_for(lambda: not self.ui.busy and self.ui.modal is None)
        self.assertIs(answers[-1], True)
        self.pipe.send_text("patch\r")
        await self.wait_for(lambda: self.ui.modal is not None)
        self.pipe.send_text("\x03")
        await self.wait_for(lambda: not self.ui.busy)
        self.assertEqual(len(answers), 8)

    async def test_web_session_approval_and_reset(self) -> None:
        answers: list[bool | Deny] = []

        def handler(line: str) -> None:
            for tool in ("web_search", "web_extract"):
                answers.append(self.ui.approve(ToolCall(tool, {})))

        self.ui.handler = handler
        self.pipe.send_text("web\r")
        await self.wait_for(lambda: "сессию" in self.screen())
        self.pipe.send_text("дв\r")
        await self.wait_for(lambda: "не распознан" in self.screen())
        self.assertEqual(answers, [])
        self.pipe.send_text("s")
        await self.wait_for(lambda: len(answers) == 2 and not self.ui.busy)
        self.assertEqual(answers, [True, True])
        self.assertTrue(self.ui.web_approved_session)
        self.ui.clear(session=True)
        self.assertFalse(self.ui.web_approved_session)

    def selected_option_visible(self) -> bool:
        dialog = self.ui.modal
        assert dialog is not None
        return "❯ " + dialog.options[dialog.index][0][:10] in self.screen()

    async def test_pickers_arrows_enter_escape_and_resume_id(self) -> None:
        archive = self.session.archive
        assert archive is not None
        archive.save(Turn("вопрос", "ответ"))
        for name in ("/model", "/skills", "/resume"):
            self.pipe.send_text(name + "\r")
            await self.wait_for(lambda: self.ui.modal is not None)
            dialog = self.ui.modal
            assert dialog is not None
            next_choice = dialog.options[(dialog.index + 1) % len(dialog.options)][1]
            self.pipe.send_text("\x1b[B")
            await self.wait_for(self.selected_option_visible)
            self.pipe.send_text("\r")
            await self.wait_for(lambda: not self.ui.busy)
            self.assertEqual(self.lines[-1], next_choice)
        self.assertEqual(self.lines[-1], "/resume " + archive.id)
        self.pipe.send_text("/model\r")
        await self.wait_for(lambda: self.ui.modal is not None)
        self.pipe.send_text("\x1b")
        await self.wait_for(lambda: not self.ui.busy)
        self.assertEqual(len(self.lines), 3)

    async def test_idle_reminders_use_worker_without_chat_or_replay(self) -> None:
        self.session.local("/task add личное @2000-01-01")
        self.session.local("/task remind T1 00:00")
        self.ui.busy = True
        timer = asyncio.create_task(self.ui._reminders(0.02))
        try:
            await asyncio.sleep(0.08)
            self.assertNotIn("Напоминания", self.screen())
            self.ui.busy = False
            await self.wait_for(lambda: "Напоминания" in self.screen())
            await asyncio.sleep(0.08)
            self.assertEqual(self.screen().count("Напоминания"), 1)
            self.assertNotIn("личное", self.screen())
            self.assertEqual(self.session.history_size, 0)
            self.assertEqual(self.lines, [])
        finally:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

    async def test_worker_events_status_bar_and_copy(self) -> None:
        (self.root / "seen.csv").write_text("x")
        main_thread = threading.get_ident()
        identities: list[int] = []
        stats = Stats()
        events = self.ui.task_events(lambda: stats)

        def handler(line: str) -> None:
            identities.append(threading.get_ident())
            assert events.on_model_start and events.on_model_end
            assert events.on_plan and events.on_plan_done and events.on_tool_done
            events.on_model_start()
            events.on_model_end({"prompt_tokens": 200, "completion_tokens": 21}, 0)
            events.on_plan(("file_read", "task_list"))
            events.on_tool_done(ToolCall("file_read", {"path": "seen.csv"}), 14, False)
            events.on_tool_done(ToolCall("task_list", {}), 4, True)
            events.on_plan_done(("done", "failed"))
            self.ui.render_answer("**отчёт**")

        self.ui.handler = handler
        self.pipe.send_text("запуск\r")
        await self.wait_for(lambda: "221 ток." in self.screen() and "✓ file_read" in self.screen())
        self.assertNotEqual(identities, [main_thread])
        self.assertIn("✗ task_list", self.screen())
        self.assertIn("18 мс", self.screen())
        self.assertIn("✦ Smith", self.screen())
        self.assertIsInstance(self.ui.items[-1], AssistantItem)
        with patch("agent.ui.layout.shutil.which", return_value=None):
            self.pipe.send_text("/copy\r")
            await self.wait_for(lambda: "Ctrl+Y" in self.screen())
        self.assertEqual(self.ui.app.clipboard.get_data().text, "**отчёт**")
        self.assertEqual(len(identities), 1)

    async def test_view_special_paths_and_markdown_do_no_io_on_redraw(self) -> None:
        from agent.images import load_workspace_image

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAABAAAAAMCAIAAADkharWAAAAFUlEQVR4nGOIOH+AJMQwqmFUA3YEAERZbVCYXXY1AAAAAElFTkSuQmCC"
        )

        name = "схема [1] (две оси).png"
        (self.root / name).write_bytes(png)
        (self.root / "demo.png").write_bytes(png)
        self.ui.handler = lambda _: self.ui.render_answer("![график](demo.png)")
        with patch("agent.images.load_workspace_image", wraps=load_workspace_image) as read:
            self.pipe.send_text(f"/view {name}\r")
            await self.wait_for(lambda: name in self.screen() and "16×12" in self.screen())
            self.pipe.send_text("показать\r")
            await self.wait_for(lambda: "график · demo.png" in self.screen())
            self.ui.feed.create_content(60, 15)
            self.ui.feed.create_content(120, 15)
            self.assertEqual(read.call_count, 2)
            self.ui.clear()
            self.assertFalse(self.ui.images._prepared)

    @unittest.skipUnless(shutil.which("rsvg-convert"), "requires rsvg-convert")
    async def test_approved_png_is_attached_even_without_model_link(self) -> None:
        chat = _ChatApp(self.session, _ERRORS, demo=False, classic=True)
        chat.view = self.ui
        chat.tty = True
        model = Mock()
        model.complete.side_effect = [
            ToolCall(
                "chart_image",
                {
                    "path": "тест 1.png",
                    "spec": '{"x":["a"],"series":[{"name":"ряд","values":[2]}]}',
                },
            ),
            Answer("Готово."),
        ]
        chat.provider = model
        events = self.ui.task_events(lambda: chat.stats)
        self.ui.handler = lambda line: chat._dispatch(line, events)
        self.pipe.send_text("сделай график\r")
        await self.wait_for(lambda: "Новый PNG" in self.screen())
        self.assertFalse((self.root / "тест 1.png").exists())
        self.pipe.send_text("y")
        await self.wait_for(lambda: "1280×720" in self.screen() and not self.ui.busy)
        self.assertIn("тест 1.png", self.ui.last_answer)
        self.assertEqual(model.complete.call_count, 2)
        self.assertNotIn("data:image", str(model.complete.call_args))

    async def test_feed_reuses_rows_and_drops_them_on_clear(self) -> None:
        with patch("agent.ui.layout.render_markdown", wraps=render_markdown) as render:
            self.ui.render_answer("**прошлый ответ**")
            self.ui.feed.create_content(80, 15)
            for i in range(10):
                self.ui.emit_reasoning(str(i))
                self.ui.feed.create_content(80, 15)
            self.assertEqual(render.call_count, 1)
            self.ui.feed.create_content(60, 15)
            self.assertEqual(render.call_count, 2)
            self.ui.clear(session=True)
            self.ui.feed.create_content(60, 15)
            self.assertFalse(self.ui.feed._rows)

    async def test_long_resume_keeps_confirmation_visible(self) -> None:
        archive = self.session.archive
        assert archive is not None
        answer = "\n".join(f"строка {i}" for i in range(60))
        archive.save(Turn("вопрос", answer))
        chat = _ChatApp(self.session, _ERRORS, demo=False, classic=True)
        chat.view = self.ui
        chat.tty = True
        for number in ("²", "9" * 5000):
            self.assertIsNone(chat._resolve_model_target(number))
        events = self.ui.task_events(lambda: chat.stats)
        self.ui.handler = lambda line: chat._dispatch(line, events)
        self.pipe.send_text("/resume " + archive.id + "\r")
        await self.wait_for(lambda: "Восстановлен диалог" in self.screen())
        self.assertIn("строка 59", self.screen())
        self.assertEqual(self.ui.last_answer, answer)

    async def test_cancel_waiting_for_model_headers_or_body(self) -> None:
        waiting = threading.Event()
        release = threading.Event()
        requests: list[int] = []

        class Stall(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                requests.append(1)
                if len(requests) > 1:
                    self.send_response_only(200)
                    self.send_header("Content-Length", "512")
                    self.end_headers()
                    self.wfile.write(b"{")
                waiting.set()
                release.wait(10)

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Stall))
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.shutdown)
        chat = _ChatApp(self.session, _ERRORS, demo=False, classic=True)
        chat.view = self.ui
        chat.tty = True
        remote = OpenAICompatibleProvider(f"http://127.0.0.1:{server.server_port}/v1")
        chat._set_provider(remote)
        events = self.ui.task_events(lambda: chat.stats)
        self.ui.handler = lambda line: chat._dispatch(line, events)
        try:
            for i in (1, 2):
                waiting.clear()
                self.pipe.send_text("проверка\r")
                await self.wait_for(waiting.is_set)
                self.pipe.send_text("\x03")
                async with asyncio.timeout(1.5):
                    await self.wait_for(lambda: not self.ui.busy)
                self.assertEqual(len(requests), i)
                await self.wait_for(lambda: "Задача отменена." in self.screen())
            self.pipe.send_text("/context\r")
            await self.wait_for(lambda: not self.ui.cancelled.is_set() and not self.ui.busy)
        finally:
            release.set()

    async def test_model_failures_report_zero_tools_and_reasoning_budget(self) -> None:
        chat = _ChatApp(self.session, _ERRORS, demo=False, classic=True)
        chat.view = self.ui
        chat.tty = True
        response = ModelResponse(None, {"completion_tokens": 1024}, "length", 3200)
        model = Mock()
        model.complete.side_effect = [
            EmptyCompletion({"completion_tokens": 44}, 0),
            response,
            response,
        ]
        chat.provider = model
        events = self.ui.task_events(lambda: chat.stats)
        self.ui.handler = lambda line: chat._dispatch(line, events)
        self.pipe.send_text("первый\r")
        await self.wait_for(lambda: "Инструменты не запускались" in self.screen())
        self.assertEqual(model.complete.call_count, 1)
        self.pipe.send_text("второй\r")
        await self.wait_for(lambda: "Часть лимита ушла на рассуждение" in self.screen())
        self.assertEqual(model.complete.call_count, 3)
        self.assertEqual(chat.stats.tools, 0)

    async def test_tty_and_classic_dispatch(self) -> None:
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdout.isatty", return_value=True),
        ):
            self.assertEqual(_is_chat_invocation(["--classic"]), (True, ["--classic"]))
            self.assertTrue(_is_chat_invocation([])[0])
            self.assertFalse(_is_chat_invocation(["--json"])[0])
        with patch("sys.stdin.isatty", return_value=False):
            self.assertFalse(_is_chat_invocation([])[0])

    async def test_web_approval_modal_is_compact_word_wrapped_and_inside_chat_pane(self) -> None:
        query = "ethnic composition Tajikistan territories 1900 present statistical data historical"
        call = ToolCall("web_search", {"query": query})
        result_box: list[bool | Deny] = []
        worker = threading.Thread(
            target=lambda: result_box.append(self.ui.approve(call)), daemon=True
        )
        worker.start()
        await self.wait_for(lambda: self.ui.modal is not None)
        await self.wait_for(lambda: "Разрешить веб-вызов?" in self.screen())
        screen = self.screen()
        self.assertIn("statistical", screen)
        # Docked menu stays above the bottom status bar.
        self.assertIn("Жду решения", screen)
        self.assertIn("Запрос", screen)
        self.assertIn("❯ 1. Да, разрешить этот вызов", screen)
        self.assertIn("2. Разрешить веб на эту сессию", screen)
        self.assertIn("3. Нет, отклонить", screen)
        lines = screen.splitlines()
        top_i = next(i for i, ln in enumerate(lines) if "Разрешить веб-вызов?" in ln)
        bot_i = next(i for i, ln in enumerate(lines) if "↑↓ Выбор" in ln)
        self.assertLessEqual(bot_i - top_i, 9)
        self.assertEqual(len(lines) - 2, bot_i)
        # Move down twice to "3. Нет, отклонить" and confirm with Enter.
        self.pipe.send_text("\x1b[B\x1b[B")
        await self.wait_for(lambda: "❯ 3. Нет, отклонить" in self.screen())
        self.pipe.send_text("\r")
        await self.wait_for(lambda: self.ui.modal is None)
        worker.join(timeout=2)
        self.assertEqual(len(result_box), 1)
        self.assertIsInstance(result_box[0], Deny)

    def test_status_bar_separates_request_history_and_cumulative_tokens(self) -> None:
        from agent.ui.layout import _status_bar
        from agent.ui.state import Inspector

        snap = Inspector("demo", "", "приватный", ratio=0.55, history_ratio=0.99, tokens=389692)
        fragments = _status_bar(snap, width=120)
        text = "".join(v for _, v, *_ in fragments)
        self.assertEqual(get_cwidth(text), 120)
        self.assertIn("Запрос ████░░░░ 55%", text)
        self.assertIn("История 99%", text)
        self.assertIn("389 692 ток.", text)
        self.assertIn("Приватно", text)
        self.assertIn("● Готов", text)
        self.assertIn("demo", text)
        self.ui.inspector = snap
        self.assertIn("/compact Сжать историю", "".join(v for _, v, *_ in self.ui._hints()))

        narrow = "".join(v for _, v, *_ in _status_bar(snap, width=42))
        self.assertLessEqual(get_cwidth(narrow), 42)
        self.assertIn("Запрос 55%", narrow)
        self.assertIn("Приватно", narrow)
        for width in range(12, 141):
            raw = _status_bar(replace(snap, model="模型" * 70), width)
            self.assertEqual(get_cwidth("".join(v for _, v, *_ in raw)), width)

    async def test_contextual_hints_never_become_input(self) -> None:
        self.assertEqual(self.ui.buffer.text, "")
        self.pipe.send_text("Привет")
        await self.wait_for(lambda: "Alt+Enter Новая строка" in self.screen())
        self.assertNotIn("Чем помочь?", self.screen())
        self.assertIn("Enter Отправить", self.screen())
        self.pipe.send_text("\r")
        await self.wait_for(lambda: "Чем помочь?" in self.screen())
        self.assertEqual(self.lines, ["Привет"])
        self.ui.busy = True
        self.ui.start_wait()
        self.ui.note_stream_chunk("часть ответа")
        self.ui.pending.append("позже")
        await self.wait_for(lambda: "Ctrl+C Остановить" in self.screen())
        self.assertIn("Пишу ответ", self.screen())
        self.assertIn("В очереди 1", self.screen())
        self.ui.cancelled.set()
        self.ui.invalidate()
        await self.wait_for(lambda: "Останавливаю" in self.screen())
        self.assertNotIn("Ctrl+C Остановить", self.screen())

    def test_response_frame_respects_cells_and_keeps_raw_markdown(self) -> None:
        answer = "**Ответ** на 中文 " + "длинный" * 14
        self.ui.render_answer(answer)
        for width in (22, 41, 96):
            content = self.ui.feed.create_content(width, 30)
            rows = [
                "".join(v for _, v, *_ in content.get_line(i)) for i in range(content.line_count)
            ]
            self.assertTrue(rows[0].startswith("╭─ ✦ Smith "))
            self.assertTrue(rows[-1].endswith("╯"))
            self.assertTrue(all(get_cwidth(row) == width for row in rows))
            self.assertIn("中文", "".join(rows))
        self.assertEqual(self.ui.last_answer, answer)

    async def test_plan_dock_appears_above_prompt_only_when_active(self) -> None:
        from agent.capabilities import PlanCapability

        self.assertNotIn("ПЛАН РАБОТЫ", self.screen())
        cap = self.session.capabilities.get("plan")
        assert isinstance(cap, PlanCapability)
        cap.plan.tool_update({"steps": "[x] Шаг один\n[*] Шаг два\n[ ] Шаг три"}, 5.0)
        self.ui.refresh()
        await self.wait_for(
            lambda: "ПЛАН РАБОТЫ  (1/3)" in self.screen() and "● Шаг два" in self.screen()
        )
        self.session.local("/plan clear")
        self.ui.refresh()
        await self.wait_for(lambda: "ПЛАН РАБОТЫ" not in self.screen())

    def test_wrap_modal_lines_respects_width_with_indent_and_drops_wrap_spaces(self) -> None:
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.utils import get_cwidth

        from agent.ui.layout import _wrap_modal_lines

        # Long unbroken token with leading indent must never overflow width or emit a blank row.
        wrapped = _wrap_modal_lines(FormattedText([("", "  " + "x" * 35)]), width=16)
        texts = ["".join(v for _, v, *_ in row) for row in wrapped]
        self.assertGreaterEqual(len(texts), 3)
        self.assertTrue(all(t.strip() for t in texts))
        self.assertTrue(all(get_cwidth(t) <= 16 for t in texts))

        # Word wrapping preserves indent without stray extra leading spaces on continuation lines.
        words = _wrap_modal_lines(
            FormattedText([("", "  alpha beta gamma delta epsilon")]), width=16
        )
        word_lines = ["".join(v for _, v, *_ in row) for row in words]
        self.assertGreaterEqual(len(word_lines), 2)
        for line in word_lines:
            self.assertLessEqual(get_cwidth(line), 16)
            self.assertTrue(line.startswith("  "))
            self.assertFalse(line.startswith("   "))
