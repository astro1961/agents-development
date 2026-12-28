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
    User["CLI / Терминал"] --> CLI["cli.main"]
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
    CLI --> Log["observability · .logs/agent.jsonl (0600)"]
    Engine --> Log
```

## Карта модулей (`agent/`)

| Модуль | Ответственность |
| --- | --- |
| `models.toml`, `agent.toml` | Реестр моделей (только транспорт и параметры генерации) и единая конфигурация агента (инструкции, `toolsets`, `confirm_tools`, `limits`) |
| `config.py` | Загрузка и строгая валидация `models.toml` и профиля агента, `apply_model()`, `demo_profile()` |
| `__main__.py`, `cli.py` | Точка входа CLI (`agent` и `agent chat`), `--model`, `--workspace`, `--profile`, `--json`, ограничение stdin и очистка вывода |
| `chat.py`, `markdown.py` | Терминальный чат (`_ChatView`, `_ChatApp`, `Stats`), компактный баннер, отделённое поле ввода (`Alt+Enter`, приватная файловая история `history.jsonl` `0600`), наглядные превью/diff при подтверждении (`PromptSession`), `/model`, `/think on\|off`, живой таймер ожидания, рендер Markdown поверх `safe()` (многострочные таблицы без обрезки с автопереходом в карточки, иерархия заголовков и вертикальный ритм) |
| `core.py`, `budget.py` | Ограниченный синхронный цикл задачи, атомарная резервация шагов/вызовов/токенов, защита `mutating`-вызовов от повтора до подтверждения |
| `providers.py`, `llm.py`, `credentials.py` | Протокол модели, общий HTTP/1.1 keep-alive + SSE клиент Chat Completions (NVIDIA, Alibaba, Cloudflare Workers AI, Ollama), привязка ключей к хостам и `O_DIRECTORY\|O_NOFOLLOW` чтение `AGENT_ENV_DIR` |
| `harness.py`, `runtime.py`, `capabilities.py` | Композиция разрешённых групп (`basic`, `web`, `memory`, `skills`, `files`, `tasks`), сессия, единая маршрутизация локальных `/`-команд |
| `hooks.py`, `policies.py` | Цепочка хуков: `DateHook`, пассивный `LanguageHook` (0 лишних символов на обычных ходах + 1 мягкий повтор при срыве алфавита), `Isolation`, `WebPolicy`, `MemoryHook`, `SkillHook`, `FilesHook`, `TasksHook`, `ApprovalHook`, `Telemetry` |
| `tools.py`, `demo.py` | Типизированный реестр `ToolSpec`/`Parameter`/`canonical_call`, безопасный AST/рекурсивный калькулятор `Decimal` (дроби, скобки, степени, проценты) без `eval` и офлайн `DemoProvider` |
| `files.py`, `tables.py` | Песочница рабочей папки (`O_DIRECTORY\|O_NOFOLLOW`, `st_nlink==1`, запрет скрытых/секретных путей, `has_secret`, `<file_data>`, CRLF `file_patch`, read-only `.docx` на stdlib с защитой от zip-bomb/XXE) и таблицы `.csv` (`utf-8`/`cp1251`), `.tsv`, `.md`, read-only `.xlsx` (stdlib), `Decimal`-агрегация и нейтрализация CSV-формул |
| `tasks.py` | Приватный чек-лист профиля `tasks.md` (`0600`, `locked()`, `<tasks_data>`, автоподхват ручных `- [ ] ...`), команды `/tasks`/`/task` и инструменты `task_*` |
| `web.py` | Подпроцесс `tavily-search` в минимальном окружении с лимитом потока 4 МБ, IDNA/IPv6-проверка `public_url()`, RFC 1123 `site:`, выбор фрагментов `excerpt()`, нумерация и проверка ссылок `[1]` |
| `memory.py`, `skills.py`, `builtin_skills/` | Приватная память профиля (`SOUL.md`/`USER.md`/`MEMORY.md` + заметки `<memory_notes>`), предложения с дословной цитатой и загрузка навыков `SKILL.md` |
| `conversation.py`, `recovery.py`, `storage.py`, `search.py` | Инкрементальный архив диалогов, `--recover` снимки прерванных задач, приватное хранилище + ReDoS-безопасный `has_secret()`, in-memory FTS5 поиск с LRU-кэшем и русской морфологией |
| `observability.py` | JSONL-логирование `.logs/agent.jsonl` (`0600`, ротация 1 МиБ × 3, `AGENT_LOG_LEVEL`, без секретов и переписки) и терминальная очистка `safe()` |

## Проверка и сопровождение

- `make check` — автономные юнит-тесты (`unittest`), `ruff check`, `ruff format --check`, `mypy --strict`.
- `make eval` — 20 сквозных сценариев поведения ядра и политик.
- `make retrieval-benchmark` — сравнение качества поиска FTS5 в памяти.
- Документы: [AGENTS.md](AGENTS.md), [DESIGN.md](DESIGN.md), [docs/TODO.md](docs/TODO.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/adr/README.md](docs/adr/README.md).
