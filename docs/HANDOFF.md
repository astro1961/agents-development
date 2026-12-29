# Smith · передача работы

**Ветка** `v2` · 29 декабря 2026 · после `b48573e` реализован первый этап v3.
Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- [Сводка по срокам](adr/0024-agenda.md) в `/agenda` работает локально. Включение счётчиков при входе — `/agenda on 09:00`, отмена — `/agenda off`. По умолчанию выключено. Нет таймера и фоновой службы.
- [Замер на 120 задачах](ROADMAP.md#ежедневная-сводка-задач) — в сводке 3 из 3 ближайших сроков, 382 символа. Ответ инструмента `task_list` по-прежнему может обрезаться, см. [TODO](TODO.md#агент-и-чат-открытые-задачи).
- `make check` — 255 тестов, Ruff и mypy прошли. `make eval` — 20/20. `make context-benchmark` — 5/5. FTS5 — 9/10. Временный профиль, CLI и два запуска в терминале — один показ, без вызова модели.
- v2.5 — [Ollama](adr/0023-ollama.md). На имитаторе HTTP/SSE 3/3. Реальная `phi4-mini:latest` отвечает, но [`make local-check`](PROVIDERS.md#как-проверить-доступ) дал 0/3 без вызовов `calculate`. Исправления и [аудит внешних хуков](archive/2026-12-29-hooks/README.md) отложены по просьбе пользователя.
- v2.1–v2.4 — [стабилизация, контекст, восстановление, память и документы](ROADMAP.md). [Сравнение Gemini SSE](PROVIDERS.md#проверка-инструментов-29-декабря-2026-года) — `gemini35` 6/6, `gemini` 4/6. Выбор по умолчанию сохранён. Слияния и публикации не было.

## Следующий шаг

- [v3](ROADMAP.md#v3-персональная-автоматизация) — повторяющиеся задачи и напоминания. Уточнить, считать ли следующую дату от срока или от выполнения. Проверить пропуск нескольких периодов, отмену и защиту от повторов при перезапуске.
- Начать с [задач](../agent/tasks.py), [команд](../agent/capabilities.py), [тестов сводки](../tests/test_agenda.py) и [проверок записи](adr/0019-interrupted-writes.md). Дневная отметка `agenda.json` независима от ревизии `tasks.md`.

## Открывать по задаче

- Ollama — [проверка сервера](../agent/ollama.py), [выбор модели](../agent/config.py), [тесты](../tests/test_ollama.py).
- Google Gemini — [подключение](PROVIDERS.md#google-gemini-gemini), [тест расчётов](../evals/tool_eval.py), [реестр](../agent/models.toml), [ключи](../agent/credentials.py), [транспорт](../agent/llm.py).
- История и сжатие — [conversation.py](../agent/conversation.py), [providers.py](../agent/providers.py), [тесты](../tests/test_context.py).
- Замеры — [context_eval.py](../evals/context_eval.py), [CLI](../evals/live_eval.py), [тесты](../tests/test_context_eval.py).
- Память — [memory.py](../agent/memory.py), [search.py](../agent/search.py), [источники](../tests/test_memory_sources.py), [очистка](../tests/test_memory_cleanup.py).
- Восстановление — [checkpoint.py](../agent/checkpoint.py), [harness.py](../agent/harness.py), [тесты с аварийным выходом](../tests/test_checkpoint.py).
- Чат — [план и сводка](../agent/chat.py), [сценарии](../tests/test_chat.py), [отмена и ошибки](../tests/test_core.py).
- Выполнение и права — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [регрессии](../tests/test_audit_regressions.py).
- Правила и устройство — [DESIGN](../DESIGN.md), [карта модулей](../ARCHITECTURE.md), [план](ROADMAP.md), [решения](adr/README.md).

При передаче обнови эту сводку. Единственная общая копия находится здесь.
