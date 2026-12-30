# Smith · передача работы

**Ветка** `v2` · 30 декабря 2026 · Cockpit Split поверх спецификации `d3cd700`. Сверь `git status -sb` и `git log -3 --oneline`. Правила в [AGENTS.md](../AGENTS.md).

## Состояние

- После `16ebf2b` проверены пять облачных пресетов, Ollama и буфер Wayland на синтетике. Исправлены длинный `/resume`, перерисовка ленты, декартовы графики Брайля (`cb73f90`, `e3f8f5e`), 7 багов ревью (`1cf1b97`), честный `duration_ms`, языковая защита и таймаут заголовков облака `45s` (`f12b7d1`, `7fe7ce9`), пристыкованная панель выбора над полем ввода (`e3f8f5e`), живой сессионный чеклист `plan_update` (`f875f93`) и встроенный вывод изображений `![alt](file.png)` / `/view` (`agent/images.py`: Kitty Unicode Placeholders + `chafa` fallback). Заведён [реестр косяков моделей](MODEL_ISSUES.md).

- [Cockpit Split](adr/0025-cockpit-split.md) — интерфейс `smith` по умолчанию в TTY. Работает на текущем `prompt-toolkit`. Бэкенд и зависимости сохранены. `smith --classic` открывает линейный чат. Pipe, однократные команды и JSON не запускают полноэкранное приложение.
- [Управление](../README.md#терминальный-чат) — `Ctrl+B` переключает инспектор, `Ctrl+O` мысли, `Ctrl+T` группы шагов. Есть меню `/` и `@`, выбор модели, диалога и навыка, `/copy`, подтверждения с diff и переспросом. Инспектор скрыт до 96 колонок.
- Один рабочий поток выполняет команды по очереди. `TaskEvents` обновляют ленту и инспектор. Смена режима приватности учитывается перед каждой строкой. `ea26b1e` прерывает ожидание HTTP-ответа модели. Подключение и работа инструментов могут завершиться с задержкой. Для системного `/copy` нужна доступная утилита буфера, иначе есть вставка через `Ctrl+Y`.
- `make check` — 320 тестов, Ruff и mypy (76 файлов) прошли. `make eval` 20/20, `make context-benchmark` 5/5 и 36 682 символа. После `7d822c8` добавлено обновление памяти других чатов до начала хода. Отдельно прошли 24 теста памяти и изоляции.
- В псевдотерминале проверены `smith` и `smith --classic` с имитатором Ollama, вызов `calculate`, панель, меню файлов, задачи, навыки, список моделей и восстановление сессии. Отдельно проверены pipe и JSON. Реальная Ollama, внешние провайдеры и системный буфер в этом прогоне не использовались.
- Предыдущий этап — [17 пунктов ревью](TODO.md#ревью-сборки-v2-от-29-декабря-2026-года), [оптимизация бюджета](ROADMAP.md#резервирование-токенов), [парные проверки облачных моделей](PROVIDERS.md#парные-проверки-облачных-моделей). Ошибки пустого ответа и расхода вывода на рассуждение воспроизведены в [тестах Cockpit](../tests/test_ui_cockpit.py).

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
