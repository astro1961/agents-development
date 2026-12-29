# Smith · передача работы

**Ветка** `v2` · 30 декабря 2026 · сборка `5e1bfb0`. Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- Закрыты [17 пунктов ревью](TODO.md#ревью-сборки-v2-от-29-декабря-2026-года). Из ядра выделены [TurnCheckpoint](../agent/checkpoint.py) и [BatchTracker](../agent/batch.py).
- [Парные проверки пяти облачных пресетов](PROVIDERS.md#парные-проверки-облачных-моделей) на синтетических данных добавлены в [tool_eval](../evals/tool_eval.py), коммит `0fccc6d`. Параметр `--pair` повторяет одну пару. Рабочие настройки и ключи не меняли.
- У `gemini` инструкция повысила долю ответов с тремя верными вычислениями с 0/3 до 3/3. У `cloudflare` с ней два пустых первых `stop`. Повтор итога допустим только после успешного инструмента. У `gemini35` третья пара прошла отдельно после HTTP 429.
- При включённом рассуждении модель NVIDIA пять раз исчерпала лимит вывода (1 024 или 2 400 токенов). Ещё одна попытка завершилась по `timeout_stream`. Без рассуждения пришли все шесть текстов, у каждого есть буквы вне русского алфавита.
- [Оценка бюджета](ROADMAP.md#резервирование-токенов) кэширует размеры определений инструментов и подбирает историю по границам ходов. Для сокращения 20 ходов до одного CPU 7,23 → 0,46 мс. Резервы и JSON совпали. Дополнительно проверены 1 596 граничных случаев на пяти пресетах без сети.
- `make check`, Ruff и mypy прошли. Две сборки `dist/5e1bfb0/agents_development-0.1.0-py3-none-any.whl` совпали побайтно. В чистых установках Python 3.11–3.14 прошли по 291 тесту, оценка 20/20, контекст 5/5 при 36 682 символах, CLI и TTY с имитатором Ollama. FTS5 — 9/10.
- Реальная Ollama и системные хуки отложены. Прежняя проверка `phi4-mini:latest` дала 0/3 без вызовов `calculate`.

## Следующий шаг

- UX/UI. Воспроизвести в [тестах чата](../tests/test_chat.py) два [сбоя](TODO.md#дополнительные-облачные-проверки) на имитаторе. В [чате](../agent/chat.py) объяснить пустой первый ответ и исчерпание вывода на рассуждение, учитывая фактические вызовы инструментов. Сохранить машинные статусы, бюджеты и правила повторов.
- После UX/UI перейти к [расширениям v3](ROADMAP.md#v3-персональная-автоматизация). Открытые ограничения `task_list` и локальной модели есть в [TODO](TODO.md).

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
