# Smith · передача работы

**Ветка** `v2` · 28 декабря 2026 · завершено сворачивание повторов и выдержка середины файла в v2.2.
Сверь состояние через `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- Стабилизация v2.1 завершена ([девять исправлений](TODO.md#ревью-v2-от-28-декабря-2026-года)). Слияния с `master` не было; ветка `v2` локально опережает `origin/v2` (после коммита).
- В v2.2 добавлены `fold_file_repeats()` (без потерь сворачивает одинаковые подряд нумерованные строки `<file_data>`) и `_file_excerpt()` (при обрезке разных строк сохраняет границы `<file_data>` и релевантную вопросу строку из середины). Автономный `context-benchmark` на строках `1/27/50/89/100` при лимитах `48 000 / 12 000 / 6 000` проходит `5/5`, а JSON за диалог упал с `336 088` до `245 584` симв.
- Проверено автономно: `make check` (`184` теста, `ruff`, `mypy --strict`), `make eval` (`20/20`), `make retrieval-benchmark` (FTS5 `9/10`), `make context-benchmark` (`5/5`).
- Ограничения: фильтр секретов распознаёт известные сигнатуры; проверка ссылок сверяет выдачу, но не факты; на реальной NVIDIA/Gemini повторный прогон `context` после фикса сжатия ещё не запускался (нужна квота).

## Следующий шаг v2.2

Перепроверить `--scenario context` на одной реальной модели (например `gemini` или `nvidia`) в пределах квоты и сравнить расход токенов/сохранность фактов на строках `1/50/100`, затем решить, пушить ли `v2` и сливать ли с `master`.

## Открывать по задаче

- Google Gemini — [подключение](PROVIDERS.md#google-gemini-gemini), [реестр](../agent/models.toml), [ключи](../agent/credentials.py), [транспорт](../agent/llm.py).
- История и сжатие — [conversation.py](../agent/conversation.py), [providers.py](../agent/providers.py), [тесты](../tests/test_context.py).
- Замеры — [context_eval.py](../evals/context_eval.py), [CLI](../evals/live_eval.py), [тесты](../tests/test_context_eval.py).
- Выполнение и права — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [регрессии](../tests/test_audit_regressions.py).
- Правила и устройство — [DESIGN](../DESIGN.md), [карта модулей](../ARCHITECTURE.md), [план](ROADMAP.md), [решения](adr/README.md).

При передаче обнови эту сводку. Единственная общая копия находится здесь.
