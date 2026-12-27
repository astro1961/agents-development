# Handoff — agents-development (2026-12-28)

## Текущее состояние репозитория
- **Путь / ветка:** `/home/astro/astro1961-repo/projects/agents-development`, ветка `master`.
- **Универсальный чат (профиль по умолчанию `agent/workspace.toml`):**
  - Работа с локальными файлами и Markdown в песочнице (`agent/files.py`: `file_list`, `file_read` с диапазонами строк и `section` по заголовкам, `file_search`, `file_write`, `file_patch`, локальная команда `/files`).
  - Таблицы на stdlib (`agent/tables.py`: `.csv`, `.tsv`, `.md`, read-only `.xlsx` с защитой от zip-bomb и XXE; `table_read`, `table_aggregate` с точной арифметикой `Decimal`, `table_write` с нейтрализацией CSV-формул).
  - Личный чек-лист задач профиля (`agent/tasks.py`: `tasks.md` с правами `0600`, `locked()`, `<tasks_data>`, локальные команды `/tasks` и `/task add|done|reopen|del`, инструменты `task_list`, `task_add`, `task_update`, `task_delete`).
  - Рендер Markdown в терминале (`agent/markdown.py` поверх `safe()`): заголовки, списки/чекбоксы, код, Unicode-таблицы, переносы, выделение `[1]` и блока `Источники`.
  - Интернет (`tavily-search`), память (`MEMORY.md`/`USER.md`/`SOUL.md` + FTS5), навыки (`SKILL.md`), архив диалогов (`/sessions`, `/resume`, `/recall`), переключение бесплатных моделей (`/model nvidia|alibaba|cloudflare`).
  - Защита границ: `confirm_tools` для записи файлов/таблиц, `Isolation` (`AskUser` перед вебом после чтения файлов/таблиц/задач), защита от непрямой инъекции в `FilesHook` и `TasksHook`.
  - Профиль `agent/research.toml` сохранён без изменений для чистого веб-исследования (`make research`).

## Быстрый запуск
```bash
# Универсальный чат (workspace.toml + текущая папка)
make chat

# С выбором модели и рабочей папки
make chat MODEL=alibaba WORKSPACE=/path/to/dir
make chat MODEL=cloudflare WORKSPACE=/path/to/dir

# Чистый исследовательский профиль
make research

# Автономные проверки
make check && make eval && make retrieval-benchmark && make benchmark
```

## Опорные документы
- Архитектура и карта модулей: `ARCHITECTURE.md`
- Проектные решения, безопасность, логирование: `DESIGN.md`
- Открытые задачи: `docs/TODO.md`
- Провайдеры и ключи: `docs/PROVIDERS.md`
- Сервис v1 / HTTP API: `docs/SERVICE.md`

## Ограничения
- **Зависимости:** только stdlib + `prompt-toolkit` (без новых зависимостей без согласования). MCP и сторонние API-сервисы (включая Hirify) пока намеренно не подключались.
- **Бюджет `$0`:** только бесплатные профили (`nvidia`, `alibaba`, `cloudflare`) и `tavily-search`.
- **Приватность:** `.logs/agent.jsonl` (`0600`) без секретов, путей, содержимого файлов и переписки; для автопрогонов использовать временный `AGENT_HOME`.
