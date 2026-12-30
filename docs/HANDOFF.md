# Smith · передача работы

**Ветка** `v2` · 31 декабря 2026 · код `36c1675` · [протокол и SHA-256](RELEASE_PLAN.md#кандидат-36c1675). Сверь `git status -sb` и `git log -3 --oneline`. [Правила](../AGENTS.md).

## Состояние

- `0.1.0` собран дважды с совпадающим SHA-256 `7df69b0b…`. Пакет в `dist/36c1675/`. Тег и публикация не выполнялись. `v2-stable` соответствует `b34ec77`. Файлы пользователя вне Git не трогать.
- `36c1675` проверяет заявления о записи Markdown и явное перечитывание таблицы по вызовам текущего хода. Допускается одна подсказка модели. Отказ не повторяется. [Ограничения распознавания](../DESIGN.md) и [история сбоев](MODEL_ISSUES.md#отчёт-после-отказа-от-записи).
- Реальные [серии отчёта](RELEASE_PLAN.md#кандидат-36c1675) прошли на Gemini 3/3 и Alibaba 3/3. Рекомендован `/model gemini`, настройка по умолчанию прежняя. Сумма и среднее в одном `table_aggregate` с `a706124`.
- `make check` и установленные wheel на Python 3.11–3.14 прошли по 387 тестов, `eval` 20/20, контекст 5/5, FTS5 9/10. `97a9dfc` устранил зависимость замера CPU от параллельной нагрузки. На Python 3.12 прошли обновление и откат с копией тестового профиля.
- `f98149f` разделяет последний запрос, активную историю и сумму токенов. `/context` показывает вклад инструкций, схем и сообщений. `866b7a6` [убирает копии](ROADMAP.md#повторные-чтения) после повторного чтения файла или таблицы. Лимиты не увеличивали.
- `3847fff` устраняет пять ложных успехов [проверки графики](../evals/graphics_eval.py). [Предыдущие замеры](MODEL_ISSUES.md) относятся к старой методике. [Графика](adr/0027-graphics.md) экспериментальна. [Расписания](adr/0026-task-schedules.md) работают при входе и открытом чате.
- Ранее проверены память, `/private` и удаление после перезапуска. Веб-ссылки после отказа проверяются с `66b64e4`. Дерево и вывод изображений исправлены в `bd0c06e` и `b66e227`.

## Следующий шаг

- Визуально проверить установленный `36c1675` в Herdr и Ghostty по [плану](RELEASE_PLAN.md). PTY пройден, реальное окно Herdr проверено на `e9ca87d`. Ghostty на этой машине отсутствует. Затем представить решение о выпуске пользователю.
- [TODO](TODO.md) содержит ограничения. Живой Ollama отложен по сообщению пользователя, использовать имитатор. Новые интеграции и расширение автоматизации остаются после выпуска.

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
