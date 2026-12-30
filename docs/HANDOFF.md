# Smith · передача работы

**Ветка** `v2` · 30 декабря 2026 · первый блок V3 поверх локальной метки `v2-stable` (`b34ec77`). Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- После `9ba5859` начат [блок графики](adr/0027-graphics.md). Локальные `chart_image` и `image_render` проверены, `make check` 339 тестов, оценка 20/20. После `1aa1630` добавлены `image_compose` и автоматический показ через `TaskEvents.on_image`. После `d09f8fe` облачная генерация Cloudflare дала PNG 1024×1024. Платный Gemini отключён, проверен на имитаторе. Далее навык и критерии остановки перед релизом.

- [Ревью V2](REVIEW-V2.md) учитывает изменения других агентов до `7d822c8`. Исправлены общие дедлайны, обновление памяти, ближайшие сроки, прерывание HTTP, длинный `/resume`, графики, изображения и `plan_update`.
- Установленный wheel V2, по 326 тестов на Python 3.11–3.14. Две сборки из `git archive b34ec77` идентичны. Публикации нет.
- [V3 · расписания](adr/0026-task-schedules.md) — [команды](../README.md#повторяющиеся-задачи-и-напоминания), [календарь](../agent/schedule.py), [хранилище](../agent/tasks.py), [тесты](../tests/test_schedule.py). `/task due|repeat|remind` работают локально. Настройка через команды Smith. При закрытом чате напоминания ждут следующего входа. После фиксации отметки авария до показа может привести к пропуску.
- `make check` 334 теста, Ruff и mypy. `make eval` 20/20, контекст 5/5 при 36 682 символах, FTS5 9/10. Пять облачных пресетов прошли расчёт, отбор по сроку, поиск нового ID по тегу и `/resume` на синтетике.
- Живые проверки Ollama остановлены по сообщению пользователя. Сервер недоступен, ранее обе проверенные модели пропустили `calculate`. Использовать имитатор до восстановления доступа. Оставить пользовательские файлы вне Git без изменений.

## Следующий шаг

- По [плану V3](ROADMAP.md#v3-персональная-автоматизация) следующий блок — календарь и планирование времени. Сначала определить границы локального календаря, часовые пояса и обработку конфликтов.
- В [TODO](TODO.md) сохранены проверка на живых Ghostty/Herdr, создание графики и отложенный аудит внешних хуков. См. [реестр сбоев моделей](MODEL_ISSUES.md).

## Открывать по задаче

- Ollama — [проверка сервера](../agent/ollama.py), [выбор модели](../agent/config.py), [тесты](../tests/test_ollama.py).
- Google Gemini — [подключение](PROVIDERS.md#google-gemini-gemini), [тест расчётов](../evals/tool_eval.py), [реестр](../agent/models.toml), [ключи](../agent/credentials.py), [транспорт](../agent/llm.py).
- История и сжатие — [conversation.py](../agent/conversation.py), [providers.py](../agent/providers.py), [тесты](../tests/test_context.py).
- Замеры — [context_eval.py](../evals/context_eval.py), [CLI](../evals/live_eval.py), [тесты](../tests/test_context_eval.py).
- Память — [memory.py](../agent/memory.py), [search.py](../agent/search.py), [источники](../tests/test_memory_sources.py), [очистка](../tests/test_memory_cleanup.py).
- Восстановление — [checkpoint.py](../agent/checkpoint.py), [harness.py](../agent/harness.py), [тесты с аварийным выходом](../tests/test_checkpoint.py).
- Чат — [команды](../agent/chat.py), [экран и клавиши](../agent/ui/layout.py), [лента](../agent/ui/state.py), [диалоги](../agent/ui/modals.py), [подсказки](../agent/ui/completer.py), [палитра](../agent/ui/theme.py).
- Выполнение и права — [core.py](../agent/core.py), [guard.py](../agent/guard.py), [регрессии](../tests/test_audit_regressions.py).
- Правила и устройство — [DESIGN](../DESIGN.md), [карта модулей](../ARCHITECTURE.md), [план](ROADMAP.md), [решения](adr/README.md), [косяки моделей](MODEL_ISSUES.md).

При передаче обнови эту сводку. Единственная общая копия находится здесь.
