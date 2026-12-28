# Smith · передача работы

**Ветка** `v2` · 29 декабря 2026 · после `13000bb` добавлено восстановление прерванных записей v2.3.
Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- [Стабилизация v2.1](TODO.md#ревью-v2-от-28-декабря-2026-года) завершена, слияния и публикации не было.
- Ревью `fcb5a17` и `03e11ed` завершено. Повторное сокращение сохраняет границы данных. В `Transcript.append()` сворачиваются подряд идущие одинаковые строки успешного чтения. Лимиты не менялись.
- [NVIDIA, строки 1/50/100](ROADMAP.md#проверка-на-nvidia) — 5/5 с учётом повторов после неверных ответов и 429. На строке 50 за диалог 56 286 → 15 434 токена. У обычных файлов с разными строками экономия может быть существенно меньше.
- v2.3 — [план пакета](adr/0018-batch-progress.md) и [проверка записей](adr/0019-interrupted-writes.md). После перезапуска в исходной папке — `/resume [ID]`, затем «продолжи». Проверенные совпадающие операции пропускаются. Для задач сверяется весь список. Неизвестный результат требует ручной проверки. В `/private` состояние только в памяти.
- `make check` — 207 тестов, Ruff и mypy прошли. `make eval` — 20/20. FTS5 — 9/10. `make context-benchmark` — 5/5. Не запускался полный live-eval.

## Следующий шаг v2.4

[Память и документы](ROADMAP.md#v24-память-и-работа-с-документами). Начать с источника и даты проверки заметки в [memory.py](../agent/memory.py). Проверить чтение старых заметок и удаление из [индекса](../agent/search.py) после `/forget`.

## Открывать по задаче

- Google Gemini — [подключение](PROVIDERS.md#google-gemini-gemini), [реестр](../agent/models.toml), [ключи](../agent/credentials.py), [транспорт](../agent/llm.py).
- История и сжатие — [conversation.py](../agent/conversation.py), [providers.py](../agent/providers.py), [тесты](../tests/test_context.py).
- Замеры — [context_eval.py](../evals/context_eval.py), [CLI](../evals/live_eval.py), [тесты](../tests/test_context_eval.py).
- Восстановление — [checkpoint.py](../agent/checkpoint.py), [harness.py](../agent/harness.py), [тесты с аварийным выходом](../tests/test_checkpoint.py).
- Чат — [план и сводка](../agent/chat.py), [сценарии](../tests/test_chat.py), [отмена и ошибки](../tests/test_core.py).
- Выполнение и права — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [регрессии](../tests/test_audit_regressions.py).
- Правила и устройство — [DESIGN](../DESIGN.md), [карта модулей](../ARCHITECTURE.md), [план](ROADMAP.md), [решения](adr/README.md).

При передаче обнови эту сводку. Единственная общая копия находится здесь.
