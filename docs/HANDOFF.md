# Smith · передача работы

**Ветка** `v2` · 30 декабря 2026 · Cockpit Split поверх спецификации `d3cd700`. Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- [Ревью V2](REVIEW-V2.md) поверх `7d822c8`. После `3dbd986` исправлен внешний дедлайн подтверждений. Изменения других агентов в графиках, итоговой панели, изображениях и плане сохранены.
- Исправлены старые сроки в `task_list`, обновление памяти между чатами, прерывание ответа модели, длинный `/resume`, ошибки масштабов графика, очистки изображений и `plan_update`.
- `make check` 326 тестов, Ruff и mypy. `make eval` 20/20, контекст 5/5 при 36 682 символах, FTS5 9/10. Пять облачных пресетов прошли расчёт, отбор просроченной задачи и `/resume`.
- Живые прогоны Ollama остановлены. Сервер недоступен, ранее обе проверенные модели пропустили `calculate`. Интеграцию проверять на имитаторе. Пользовательские файлы вне Git оставить без изменений.

## Следующий шаг

- Проверить в живом терминале Ghostty/Herdr свежий `smith` (`8a85791`): пристыкованную панель выбора над полем ввода (`↑↓ + Enter`), живой `ПЛАН РАБОТЫ` (`plan_update`) и вывод картинок через `/view файл.png`.
- Реализовать инструменты создания графики (`chart_image` через `rsvg-convert` и/или `image_generate` через Cloudflare FLUX / Gemini) — детали в [TODO](TODO.md).
- После UX/UI вернуться к [плану v3](ROADMAP.md#v3-персональная-автоматизация). Реестр ошибок моделей — в [MODEL_ISSUES](MODEL_ISSUES.md).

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
