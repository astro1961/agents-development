# Архитектура личного агента

## Обзор

Приложение — компактный терминальный и CLI-агент на Python 3.11+ с единственной runtime-зависимостью (`prompt-toolkit`). Архитектура разделяет **реестр моделей** ([agent/models.toml](agent/models.toml)) и **единую конфигурацию агента** ([agent/agent.toml](agent/agent.toml)):

- `smith` (симлинк `~/.local/bin/smith` → `bin/smith`), `make chat` или `python3 -m agent chat` запускают универсального ассистента из любой рабочей папки с файлами, Markdown, документами `.docx`, таблицами (`.csv`, `.tsv`, `.md`, `.xlsx`), задачами, веб-поиском Tavily, памятью Markdown, навыками, точным калькулятором, архивом диалогов и рендером Markdown в терминале.
- Модели (`nvidia`, `alibaba`, `cloudflare`, `local`) переключаются единым флагом `--model <имя>` или внутри чата через `/model <имя>` без смены `profile_id` — память, задачи и архив диалогов остаются в одном каталоге профиля `agent`.
- `make demo` (`python3 -m agent chat --demo`) и однократный `python3 -m agent '12 × 7'` работают офлайн без сети и ключей.

```sh
smith                                      # запуск чата из любой папки (через ~/.local/bin/smith)
smith --model alibaba --workspace /path    # чат с выбранной моделью и папкой
smith '1000 - 15%'                         # однократный офлайн-расчёт
smith --model nvidia 'Привет'              # однократный запрос к облачной модели
make chat                                  # запуск чата из корня репозитория
make demo                                  # офлайн-показ без сети и LLM
```

## Схема компонентов

```mermaid
flowchart TD
    User["CLI / Терминал / smith"] --> CLI["cli.smith_main / cli.main"]
    Models["models.toml · реестр моделей"] --> Config["config.load_profile"]
    AgentCfg["agent.toml · единый конфиг агента"] --> Config
    Config --> CLI
    CLI -->|chat| Chat["chat._ChatApp + _ChatView"]
    Chat --> Markdown["markdown.render_markdown"]
    Chat -->|--recover| Recovery["recovery.Recovery"] --> Hooks
    CLI --> Runtime["runtime.open_session"]
    Chat --> Runtime
    Runtime --> Session["harness.Session"]
    Runtime --> Caps["capabilities.Capability"]
    Caps --> Web["web.Web"] --> Tavily["tavily-search"]
    Caps --> Memory["memory.Memory"] --> ProfileDir["Профиль · Markdown (0700/0600)"]
    Caps --> Tasks["tasks.Tasks"] --> ProfileDir
    Caps --> Skills["skills.Skills"] --> Builtin["builtin_skills / SKILL.md"]
    Caps --> Files["files.Workspace + tables.Tables"] --> WS["Рабочая папка (--workspace)"]
    Caps --> Basic["demo.basic_tools · AST Decimal calculate"]
    Memory --> FTS["search.search_files · SQLite FTS5 :memory:"]
    Archive -->|/recall| FTS
    Session --> History["conversation.History"]
    Session -->|chat + sessions| Archive["conversation.Archive"] --> ProfileDir
    Session --> Hooks["hooks.Hooks"]
    Hooks --> Policies["policies · Date, Language, Isolation, Web, Memory, Skill, Files, Tasks, Approval, Telemetry"]
    Session --> Registry["tools.Registry"]
    Chat --> Engine["core.run_task"]
    CLI --> Engine
    Engine --> Budget["budget.Budget"]
    Engine --> Provider["providers.Provider"]
    Provider -.-> Demo["demo.DemoProvider"]
    Provider -.-> LLM["llm.OpenAICompatibleProvider / NVIDIAProvider"]
    Credentials["credentials · env / AGENT_ENV_DIR"] --> LLM
    CLI --> Log["observability · AGENT_LOG_PATH / .logs/agent.jsonl (0600)"]
    Engine --> Log
```

## Карта модулей (`agent/`)

| Модуль | Ответственность |
| --- | --- |
| `models.toml`, `agent.toml` | Реестр моделей (только транспорт и параметры генерации) и единая конфигурация агента (инструкции, `toolsets`, `confirm_tools`, `limits`) |
| `config.py` | Загрузка и строгая валидация `models.toml` и профиля агента (`read_builtin_text` для ресурсов пакета, `read_md` для пользовательских профилей), `apply_model()` с сохранением строгого `max_tokens`, `demo_profile()` |
| `__main__.py`, `cli.py`, `bin/smith` | Точки входа `smith` (`cli.smith_main` с общими `AGENT_ENV_DIR`/`AGENT_LOG_PATH`, симлинк `~/.local/bin/smith` и `[project.scripts]`) и `agent` (`cli.main`), авто-чат в TTY, `--model`, `--workspace`, `--profile`, `--json`, ограничение stdin и очистка вывода |
| `chat.py`, `markdown.py` | Терминальный чат (`_ChatView`, `_ChatApp`, `Stats`), компактный баннер, отделённое поле ввода (`Alt+Enter`, приватная ротируемая история `history.jsonl` `0600` с фильтром `/private` и команд памяти), полные превью/diff при подтверждении (`PromptSession`, раскрытие `полный`/`п`), значки `✓`/`✗`, предупреждение о выполненных записях при сбое, `/model`, `/think on\|off`, живой таймер ожидания, рендер Markdown поверх `safe()` (многострочные таблицы без обрезки с автопереходом в карточки, узкая ширина терминала, иерархия заголовков и вертикальный ритм) |
| `core.py`, `budget.py` | Ограниченный синхронный цикл задачи, атомарная резервация шагов/вызовов/токенов, превалидация `ToolBatch` до мутаций, `ActionError` (`Observation.error=True`) с явным блоком «Невыполненные изменения» при неразрешённой ошибке записи и защита `mutating`-вызовов от повтора |
| `providers.py`, `llm.py`, `credentials.py` | Протокол модели, общий HTTP/1.1 keep-alive + SSE клиент Chat Completions (NVIDIA, Alibaba, Cloudflare Workers AI, Ollama), привязка ключей к хостам и `O_DIRECTORY\|O_NOFOLLOW` чтение `AGENT_ENV_DIR` |
| `harness.py`, `runtime.py`, `capabilities.py` | Композиция разрешённых групп (`basic`, `web`, `memory`, `skills`, `files`, `tasks`), сессия, единая маршрутизация и `split(None, 1)`-разбор локальных `/`-команд, уведомление хуков `on_history_restored()` при `/resume` |
| `hooks.py`, `policies.py` | Цепочка хуков: `DateHook`, пассивный `LanguageHook` (0 лишних символов на обычных ходах + 1 мягкий повтор при срыве алфавита), `Isolation` (сессионный taint по файлам/задачам/памяти, сохраняется при `/resume` и сбрасывается на `/new`), `WebPolicy`, `MemoryHook`, `SkillHook`, `FilesHook`, `TasksHook`, `ApprovalHook`, `Telemetry` |
| `tools.py`, `demo.py` | Типизированный реестр `ToolSpec`/`Parameter`/`ActionError`/`canonical_call`, безопасный рекурсивный калькулятор `Decimal` (дроби, вложенные скобки, степени, проценты) без `eval` и офлайн `DemoProvider` |
| `files.py`, `tables.py` | Песочница рабочей папки (`O_DIRECTORY\|O_NOFOLLOW`, `flock`, `0600` и сохранение прав, `os.link` для `create`, запрет скрытых/секретных путей, `has_secret`, `<file_data>`, CRLF `file_patch`, read-only `.docx` на stdlib) и таблицы `.csv` (`utf-8`/`cp1251`), `.tsv`, `.md`, read-only `.xlsx` (stdlib) с проверкой лимитов, валют, дублей заголовков, пропусков, формул `<f>` во всех задействованных колонках и сверкой схемы при `append` |
| `tasks.py` | Приватный чек-лист профиля `tasks.md` (`0600`, `locked()`, `<tasks_data>`, монотонный счётчик `next_id`, отказ на дубли ID, подтверждение `task_delete`, автоподхват ручных `- [ ] ...`), команды `/tasks`/`/task` и инструменты `task_*` |
| `web.py` | Подпроцесс `tavily-search` в минимальном окружении с лимитом потока 4 МБ, IDNA/IPv6-проверка `public_url()`, RFC 1123 `site:`, выбор фрагментов `excerpt()`, нумерация и проверка ссылок `[1]` (с отличием JSON и явных локальных ссылок на пункты/приложения документа) |
| `memory.py`, `skills.py`, `builtin_skills/` | Приватная память профиля (`SOUL.md`/`USER.md`/`MEMORY.md` + заметки `<memory_notes>`), предложения с дословной цитатой и загрузка встроенных (`read_builtin_text`) и пользовательских навыков `SKILL.md` |
| `conversation.py`, `recovery.py`, `storage.py`, `search.py` | Инкрементальный архив диалогов, `--recover` снимки прерванных задач с привязкой к абсолютному пути `workspace`, приватное хранилище + ReDoS-безопасный `has_secret()`, in-memory FTS5 поиск с LRU-кэшем и русской морфологией |
| `observability.py` | JSONL-логирование `.logs/agent.jsonl` / `AGENT_LOG_PATH` (`0600`, создаваемый каталог `0700` без изменения прав существующего, ротация 1 МиБ × 3, `AGENT_LOG_LEVEL`, без секретов и переписки) и терминальная очистка `safe()` |

## Проверка и сопровождение

- `make check` — автономные юнит-тесты (`unittest`), `ruff check`, `ruff format --check`, `mypy --strict`.
- `make eval` — 20 сквозных сценариев поведения ядра и политик.
- `make retrieval-benchmark` — сравнение качества поиска FTS5 в памяти.
- Документы: [AGENTS.md](AGENTS.md), [DESIGN.md](DESIGN.md), [docs/TODO.md](docs/TODO.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/adr/README.md](docs/adr/README.md).
