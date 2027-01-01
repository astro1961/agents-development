import io
import json
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from agent.chat import Stats, safe
from agent.cli import main
from agent.llm import read_stream
from agent.markdown import render_markdown
from agent.observability import LOG_PATH
from agent.providers import Answer, ProviderFailure
from agent.tools import ToolCall


def stream(*events: object) -> Mock:
    response = Mock()
    response.readline.side_effect = [
        *(b"data: " + json.dumps(event).encode() + b"\n" for event in events),
        b"data: [DONE]\n",
    ]
    return response


class ChatTests(unittest.TestCase):
    def test_batch_plan_in_terminal_only_and_before_results(self) -> None:
        from agent.chat import _ChatView
        from agent.config import demo_profile
        from agent.core import run_task
        from agent.providers import ToolBatch
        from agent.runtime import open_session

        call = ToolCall("calculate", {"expression": "123456+1"})
        for tty in (True, False):
            with (
                self.subTest(tty=tty),
                open_session(demo_profile()) as session,
                patch("agent.chat.PromptSession"),
                redirect_stdout(io.StringIO()) as output,
            ):
                view = _ChatView(session, tty=tty, cloud=False)
                model = Mock()
                model.complete.side_effect = [ToolBatch((call, call)), Answer("ok")]
                result = run_task("посчитай", session, model, events=view.task_events(Stats))
                self.assertEqual((result.status, result.tool_calls), ("ok", 1))
                printed = output.getvalue()
                self.assertNotIn("123456", printed)
                if tty:
                    self.assertLess(printed.index("План · calculate ×2"), printed.index("✓"))
                    self.assertLess(printed.index("✓"), printed.index("Итог · выполнено 1/2"))
                    self.assertIn("пропущено №2", printed)
                else:
                    self.assertNotIn("План", printed)
                    self.assertNotIn("Итог", printed)

    def test_reply_and_usage(self) -> None:
        stats = Stats()
        parts: list[str] = []
        for i in (10, 25):
            response = stream(
                {"choices": [{"delta": {"content": "При"}}]},
                {"choices": [{"delta": {"content": "вет"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": i, "completion_tokens": 4}},
            )
            result = read_stream(response, parts.append, float("inf"))
            stats.record(result.usage)
            self.assertEqual(result.decision, Answer("Привет"))
        self.assertEqual(parts, ["При", "вет"] * 2)
        self.assertEqual((stats.context, stats.incoming, stats.outgoing), (25, 35, 8))

    def test_split_tool_call(self) -> None:
        first = {
            "index": 0,
            "id": "one",
            "function": {"name": "calculate", "arguments": '{"expression":'},
        }
        second = {"index": 0, "function": {"arguments": '"2*3"}'}}
        response = stream(
            {"choices": [{"delta": {"tool_calls": [first]}}]},
            {"choices": [{"delta": {"tool_calls": [second]}, "finish_reason": "tool_calls"}]},
        )
        result = read_stream(response, Mock(), float("inf")).decision
        self.assertIsInstance(result, ToolCall)
        assert isinstance(result, ToolCall)
        self.assertEqual(result.call_id, "one")
        self.assertEqual(result.arguments, {"expression": "2*3"})

    def test_incomplete_stream(self) -> None:
        response = Mock()
        response.readline.return_value = b""
        with self.assertRaises(ProviderFailure):
            read_stream(response, Mock(), float("inf"))
        with self.assertRaises(TimeoutError):
            read_stream(response, Mock(), 0)
        self.assertEqual(safe("a\x1b[2J\rb"), "a[2Jb")

    def test_guided_demo_runs_engine_offline(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            chdir(folder),
            redirect_stdout(io.StringIO()) as out,
            patch("agent.credentials.credential") as key,
            patch("agent.llm.HTTPSConnection") as http,
        ):
            self.assertEqual(main(["chat", "--demo"]), 0)
            logs = LOG_PATH.read_text()
        key.assert_not_called()
        http.assert_not_called()
        text = out.getvalue()
        self.assertIn("04 / 04", text)
        self.assertIn("1.25", text)
        self.assertIn("Совпадений нет", text)
        self.assertEqual(text.count("✓ calculate"), 2)
        self.assertEqual(text.count("✓ search_demo_jobs"), 2)
        self.assertIn("walkthrough_finished", logs)
        self.assertNotIn("вакансии Rust", logs)
        self.assertNotIn("Тестовая компания", logs)

    def test_commands(self) -> None:
        output = io.StringIO()
        commands = "12 * 7\n/tools\n/stats\n/new\n/stats\n/exit\n"
        with (
            tempfile.TemporaryDirectory() as folder,
            chdir(folder),
            patch("sys.stdin", io.StringIO(commands)),
            redirect_stdout(output),
        ):
            cfg = Path(folder) / "demo.toml"
            cfg.write_text('instructions = "test"\ntools = ["calculate", "search_demo_jobs"]\n')
            self.assertEqual(main(["chat", "--profile", str(cfg)]), 0)
        self.assertIn("84", output.getvalue())
        self.assertIn("search_demo_jobs", output.getvalue())
        self.assertIn("пары: 1/4", output.getvalue())
        self.assertIn("пары: 0/4", output.getvalue())

    def test_key_priority(self) -> None:
        from agent.config import load_registry
        from agent.credentials import credential

        nvidia_url = load_registry().providers["nvidia"].base_url or ""
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"HOME": folder, "AGENT_ENV_DIR": folder}, clear=True),
        ):
            llm_dir = Path(folder) / "llm"
            llm_dir.mkdir()
            (llm_dir / "providers.env").write_text("export NVIDIA_API_KEY='file-test' # comment\n")
            self.assertEqual(credential(nvidia_url, "NVIDIA_API_KEY"), "file-test")
            os.environ["NVIDIA_API_KEY"] = "env-test"
            self.assertEqual(credential(nvidia_url, "NVIDIA_API_KEY"), "env-test")

    def test_reasoning_stream_and_model_in_usage_bar(self) -> None:
        stats = Stats()
        self.assertIn("alibaba ·", stats.line("alibaba"))
        self.assertNotIn("·", stats.line())
        thoughts: list[str] = []
        response = stream(
            {"choices": [{"delta": {"reasoning_content": "Думаю "}}]},
            {"choices": [{"delta": {"reasoning": "над ответом."}}]},
            {"choices": [{"delta": {"content": "Готово"}, "finish_reason": "stop"}]},
        )
        # Buffered answer (emit=None) still streams reasoning live (used in research.toml).
        parsed = read_stream(response, None, float("inf"), emit_reasoning=thoughts.append)
        self.assertEqual(parsed.decision, Answer("Готово"))
        self.assertEqual("".join(thoughts), "Думаю над ответом.")
        self.assertEqual(parsed.reasoning_chars, len("Думаю над ответом."))

    def test_default_agent_chat_model_switching_and_provider_close(self) -> None:
        from agent.llm import OpenAICompatibleProvider
        from agent.providers import ModelResponse

        closed: list[str] = []

        class FakeProvider(OpenAICompatibleProvider):
            def __init__(self, label: str, emit_reasoning: object = None) -> None:
                super().__init__("http://127.0.0.1:1/v1")
                self.label = label
                self._emit_reasoning = emit_reasoning

            def complete(self, request: object, *, timeout: float) -> ModelResponse:
                if callable(self._emit_reasoning):
                    self._emit_reasoning("шаг 1")
                return ModelResponse(Answer(f"ответ от {self.label}"), {"total_tokens": 10})

            def close(self) -> None:
                closed.append(self.label)

        def fake_build(
            profile: object,
            emit: object,
            emit_reasoning: object,
        ) -> FakeProvider | None:
            name = getattr(getattr(profile, "model", None), "name", "")
            if "llama" in name:
                return None  # simulate missing Cloudflare key
            return FakeProvider(name, emit_reasoning=emit_reasoning)

        output = io.StringIO()
        cmds = (
            "/model\n/files\n/task add Тестовая задача !high\n/tasks\n"
            "привет\n/think off\nещё раз\n/think on\n"
            "/model cloudflare\n/model nvidia\n/stats\n/exit\n"
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            chdir(folder),
            patch.dict(os.environ, AGENT_HOME=folder),
            patch("agent.chat._build_provider", side_effect=fake_build),
            patch("sys.stdin", io.StringIO(cmds)),
            redirect_stdout(output),
        ):
            Path(folder, "sample.md").write_text("# Заголовок\n")
            code = main(["chat", "--model", "alibaba", "--workspace", folder])
            logs = LOG_PATH.read_text()
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("alibaba · qwen-flash", text)
        self.assertIn("sample.md", text)
        self.assertIn("Тестовая задача", text)
        # Thoughts shown by default (turn 1), hidden after /think off (turn 2).
        self.assertEqual(text.count("· мысли: шаг 1"), 1)
        self.assertIn("Показ мыслей и шагов в терминале: включён", text)
        self.assertIn("Показ мыслей и шагов в терминале: скрыт", text)
        self.assertIn("ответ от qwen-flash", text)
        self.assertIn("Проверьте ключ модели", text)
        self.assertIn("Модель переключена: nvidia", text)
        self.assertIn("история текущего диалога будет передана новой модели", text)
        self.assertIn("nvidia ·", text)
        self.assertIn(".logs/agent.jsonl", text)
        # First provider closed on switch, second closed on /exit.
        self.assertIn("qwen-flash", closed)
        self.assertIn("nvidia/nemotron-3.5-lightning-30b-a3b", closed)
        self.assertIn('"event": "model_switched"', logs)
        self.assertIn('"profile": "agent"', logs)
        self.assertNotIn("шаг 1", logs)
        self.assertNotIn("Тестовая задача", logs)

    def test_markdown_renderer_formats_elements_and_strips_control_chars(self) -> None:
        sample = (
            "# Заголовок \x1b[31mопасный\x1b[0m\n\n"
            "Текст с **жирным**, *курсивом*, `кодом` и ссылкой [1].\n\n"
            "- [x] Готово\n"
            "- [ ] В работе\n\n"
            "| Товар | Сумма |\n"
            "| --- | ---: |\n"
            "| Хлеб | 50 |\n\n"
            "```python\n"
            "x = **not_bold**\n"
            "```\n\n"
            "Источники\n"
            "[1] Документация\n"
            "    https://docs.python.org/3/\n"
        )
        rendered = render_markdown(sample, width=80)
        joined = "".join(item[1] for item in rendered)
        self.assertNotIn("\x1b", joined)
        self.assertIn("Заголовок", joined)
        self.assertIn("жирным", joined)
        self.assertNotIn("**жирным**", joined)
        self.assertIn("☑ ", joined)
        self.assertIn("☐ ", joined)
        self.assertIn("─┼─", joined)
        self.assertIn("x = **not_bold**", joined)
        self.assertIn("Источники", joined)
        self.assertIn("https://docs.python.org/3/", joined)
        styles = {item[0] for item in rendered if item[0]}
        self.assertIn("bold", styles)
        self.assertIn("italic", styles)
        self.assertIn("bold #e0af68", styles)

    def test_markdown_math_table_inline_single_col_and_approval_safety(self) -> None:
        md = (
            "Формула: 2 * 3 * 4 = 24 и **жирный *внутри* жирного**.\n\n"
            "| Показатель | Значение |\n"
            "| - | --: |\n"
            "| **Итого** | `2000` [1] |\n\n"
            "| Имя |\n"
            "| --- |\n"
            "| Алиса |\n"
        )
        rendered = render_markdown(md, width=80)
        plain = "".join(item[1] for item in rendered)
        self.assertIn("2 * 3 * 4 = 24", plain)
        self.assertIn("жирный внутри жирного", plain)
        self.assertNotIn("**Итого**", plain)
        self.assertNotIn("`2000`", plain)
        self.assertIn("Итого", plain)
        self.assertIn("─┼─", plain)
        self.assertIn("───", plain)
        self.assertIn("Алиса", plain)
        styles = {item[0] for item in rendered if item[0]}
        self.assertIn("bold", styles)
        self.assertIn("#e5c07b", styles)
        self.assertIn("bold #e0af68", styles)

        # Wide tables wrap cell text across lines instead of truncating with "…".
        wide_table = (
            "Обзор фильмов:\n"
            "| Название | Год | Описание |\n"
            "| --- | ---: | --- |\n"
            "| **Всё везде и сразу** | 2022 | Абсурдная фантастическая комедия о мультивселенной "
            "и семейных отношениях, которая получила семь премий Оскар.<br>Рекомендуется смотреть "
            "вечером. |\n"
            "| Главный герой | 2021 | Лёгкая комедия про NPC внутри видеоигры, осознавшего себя. |"
        )
        wide_plain = "".join(item[1] for item in render_markdown(wide_table, width=72))
        self.assertNotIn("…", wide_plain)
        self.assertNotIn("<br>", wide_plain)
        wide_words = " ".join(wide_plain.split())
        self.assertIn("семь премий Оскар.", wide_words)
        self.assertIn("вечером.", wide_words)
        self.assertIn("осознавшего себя.", wide_words)
        self.assertIn("┄┼┄", wide_plain)
        self.assertIn("Обзор фильмов:\n\n", wide_plain)

        # Ultra-wide tables with many columns automatically fall back to readable cards.
        many_cols = (
            "| Проект | Стек | Статус | Команда | Бюджет | Примечания |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Альфа | Python, SQLite | В работе | Бэкенд и аналитика | 120 000 ₽ | "
            "Нужно завершить интеграцию и документацию до конца месяца |"
        )
        card_plain = "".join(item[1] for item in render_markdown(many_cols, width=72))
        self.assertNotIn("…", card_plain)
        self.assertIn("1. Альфа", card_plain)
        self.assertIn("Примечания:", card_plain)
        self.assertIn("до конца месяца", " ".join(card_plain.split()))

        # Inline markdown extensions without mangling snake_case or Python dunders.
        inline_md = (
            "# Главный заголовок\n"
            "Текст с ***жирным курсивом***, __двойным подчёркиванием__, _курсивом_, "
            "~~устаревшим~~, `foo_bar`, snake_case_name и __init__.\n"
            "Конец строки с **акцентом**, который не отрывает запятую."
        )
        inline_rendered = render_markdown(inline_md, width=60)
        inline_plain = "".join(item[1] for item in inline_rendered)
        inline_styles = {item[0] for item in inline_rendered if item[0]}
        self.assertIn("Главный заголовок\n─────────────────\n\n", inline_plain)
        self.assertIn("жирным курсивом", inline_plain)
        self.assertIn("двойным подчёркиванием", inline_plain)
        self.assertIn("курсивом", inline_plain)
        self.assertIn("устаревшим", inline_plain)
        self.assertIn("snake_case_name", inline_plain)
        self.assertIn("__init__", inline_plain)
        self.assertNotIn("__двойным", inline_plain)
        self.assertNotIn("~~устаревшим~~", inline_plain)
        self.assertIn("акцентом,", inline_plain)
        self.assertIn("bold italic", inline_styles)
        self.assertTrue(any("strike" in s for s in inline_styles))

        # approve() handles short "д" and recovers from UnicodeDecodeError without hook_error.
        from agent.chat import chat_loop
        from agent.config import load_profile
        from agent.runtime import open_session

        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            profile_path = Path(folder) / "confirm.toml"
            profile_path.write_text(
                'instructions="test"\ntools=["calculate"]\nconfirm_tools=["calculate"]\n'
            )
            fake_prompt = Mock()
            fake_prompt.prompt.side_effect = ["4*3", "4*3", "/exit"]
            fake_confirm = Mock()
            fake_confirm.prompt.side_effect = [
                UnicodeDecodeError("utf-8", b"\xd1", 0, 1, "invalid"),
                "д",
            ]
            out = io.StringIO()
            with (
                open_session(load_profile(profile_path)) as session,
                patch("sys.stdin.isatty", return_value=True),
                patch.object(out, "isatty", return_value=True),
                patch("agent.chat.PromptSession", side_effect=[fake_confirm, fake_prompt]),
                patch("agent.chat.HSplit", return_value=Mock()),
                patch(
                    "agent.chat.print_formatted_text",
                    side_effect=lambda ft: print("".join(i[1] for i in ft)),
                ),
                redirect_stdout(out),
            ):
                self.assertEqual(chat_loop(session, {}, classic=True), 0)
            text = out.getvalue()
            self.assertNotIn("Ошибка хука", text)
            self.assertIn("12", text)

    def test_approval_previews_and_private_file_history(self) -> None:
        from stat import S_IMODE

        from agent.chat import _PrivateFileHistory, format_approval_preview

        patch_preview = format_approval_preview(
            ToolCall("file_patch", {"path": "a.md", "old_text": "было", "new_text": "стало"})
        )
        patch_text = "".join(item[1] for item in patch_preview)
        self.assertIn("a.md", patch_text)
        self.assertIn("- было", patch_text)
        self.assertIn("+ стало", patch_text)
        self.assertIn("#f7768e", {item[0] for item in patch_preview})
        self.assertIn("#9ece6a", {item[0] for item in patch_preview})

        write_preview = "".join(
            item[1]
            for item in format_approval_preview(
                ToolCall("file_write", {"path": "out.md", "content": "# Заголовок\nТекст"})
            )
        )
        self.assertIn("создать", write_preview)
        self.assertIn("│ # Заголовок", write_preview)

        web_preview = "".join(
            item[1]
            for item in format_approval_preview(ToolCall("web_search", {"query": "python docs"}))
        )
        self.assertIn("«python docs»", web_preview)

        with tempfile.TemporaryDirectory() as folder:
            hist_path = Path(folder) / "history.jsonl"
            hist = _PrivateFileHistory(hist_path)
            hist.store_string("первый запрос")
            hist.store_string("token=nvapi-1234567890abcdef")
            hist.store_string("второй запрос")
            self.assertEqual(S_IMODE(hist_path.stat().st_mode), 0o600)
            loaded = _PrivateFileHistory(hist_path).load_history_strings()
            self.assertEqual(loaded, ["второй запрос", "первый запрос"])

    def test_startup_banner_renders_each_item_on_its_own_line(self) -> None:
        from agent.chat import _ChatApp
        from agent.config import DEFAULT_PROFILE, load_profile
        from agent.runtime import open_session

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, ws = root / "home", root / "astro"
            home.mkdir()
            ws.mkdir()
            with (
                patch.dict(os.environ, {"AGENT_HOME": str(home), "AGENT_WORKSPACE": str(ws)}),
                open_session(load_profile(DEFAULT_PROFILE), chat=True) as session,
                patch("agent.chat._web_ready", return_value=True),
            ):
                app = _ChatApp(session, {}, demo=False, classic=True)
                out = io.StringIO()
                with redirect_stdout(out):
                    app._print_banner()
        lines = out.getvalue().splitlines()
        self.assertEqual(
            lines,
            [
                f"◆ Agent · {app.model_badge} ({app.model_name}) · папка: astro · /help",
                "◆ Файлы (/files)",
                "◆ Задачи (/tasks)",
                "◆ Память (/memory)",
                "◆ Веб: готов",
                f"◆ Модели (/model {'|'.join(app.presets)})",
                "◆ Alt+Enter — перенос",
                "◆ /model — смена модели",
                "◆ /resume — прошлый чат",
                "◆ Ctrl+C×2 или /exit — выход",
            ],
        )
