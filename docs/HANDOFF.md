# Smith · передача работы

**Ветка** `v2` · 29 декабря 2026 · после `dd59488` добавлены источники и проверка заметок v2.4.
Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- [Стабилизация v2.1](TODO.md#ревью-v2-от-28-декабря-2026-года) завершена, слияния и публикации не было.
- Ревью `fcb5a17` и `03e11ed` завершено. Повторное сокращение сохраняет границы данных. В `Transcript.append()` сворачиваются подряд идущие одинаковые строки успешного чтения. Лимиты не менялись.
- [NVIDIA, строки 1/50/100](ROADMAP.md#проверка-на-nvidia) — 5/5 с учётом повторов после неверных ответов и 429. На строке 50 за диалог 56 286 → 15 434 токена. У обычных файлов с разными строками экономия может быть существенно меньше.
- v2.3 — [план пакета](adr/0018-batch-progress.md) и [проверка записей](adr/0019-interrupted-writes.md). После перезапуска в исходной папке — `/resume [ID]`, затем «продолжи». Проверенные совпадающие операции пропускаются. Для задач сверяется весь список. Неизвестный результат требует ручной проверки. В `/private` состояние только в памяти.
- v2.4 — [происхождение заметок](adr/0020-memory-sources.md), `/cite` и `/verify ID [N]`. Только пользователь ставит дату. При правке она сбрасывается. `/forget`, `/edit` и соответствующие `/accept` очищают совпадения в активном чате и закрывают затронутые индексы текущего процесса. Независимые копии в других чатах и документах остаются.
- `make check` — 220 тестов, Ruff и mypy прошли. `make eval` — 20/20. FTS5 — 9/10. `make context-benchmark` — 5/5. Проверены локальные команды в восьми запусках `bin/smith`. В этом этапе облачные модели не вызывались.

## Следующий шаг v2.4

[Память и документы](ROADMAP.md#v24-память-и-работа-с-документами). Поиск по выбранным папкам. Сверить существующие `file_search` и `Workspace` в [files.py](../agent/files.py), начать с тестов границ папки, ссылок и указания места совпадения. Сохранить режим чтения.

## Открывать по задаче

- Google Gemini — [подключение](PROVIDERS.md#google-gemini-gemini), [реестр](../agent/models.toml), [ключи](../agent/credentials.py), [транспорт](../agent/llm.py).
- История и сжатие — [conversation.py](../agent/conversation.py), [providers.py](../agent/providers.py), [тесты](../tests/test_context.py).
- Замеры — [context_eval.py](../evals/context_eval.py), [CLI](../evals/live_eval.py), [тесты](../tests/test_context_eval.py).
- Память — [memory.py](../agent/memory.py), [search.py](../agent/search.py), [источники](../tests/test_memory_sources.py), [очистка](../tests/test_memory_cleanup.py).
- Восстановление — [checkpoint.py](../agent/checkpoint.py), [harness.py](../agent/harness.py), [тесты с аварийным выходом](../tests/test_checkpoint.py).
- Чат — [план и сводка](../agent/chat.py), [сценарии](../tests/test_chat.py), [отмена и ошибки](../tests/test_core.py).
- Выполнение и права — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [регрессии](../tests/test_audit_regressions.py).
- Правила и устройство — [DESIGN](../DESIGN.md), [карта модулей](../ARCHITECTURE.md), [план](ROADMAP.md), [решения](adr/README.md).

При передаче обнови эту сводку. Единственная общая копия находится здесь.
