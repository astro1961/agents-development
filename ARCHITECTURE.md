# Архитектура личного агента

## Обзор

Приложение — компактный терминальный и CLI-агент на Python 3.11+ с единственной runtime-зависимостью (`prompt-toolkit`). Архитектура разделяет **реестр моделей** ([agent/models.toml](agent/models.toml)), **единую конфигурацию агента** ([agent/agent.toml](agent/agent.toml)) и **сохранённые пользовательские настройки чата** (`profiles/agent/settings.json`):

- `smith` (симлинк `~/.local/bin/smith` → `bin/smith`), `make chat` или `python3 -m agent chat` запускают универсального ассистента из любой рабочей папки с файлами, Markdown, `.docx`, `.pdf`, таблицами (`.csv`, `.tsv`, `.md`, `.xlsx`), задачами, веб-поиском Tavily, памятью Markdown, навыками (`check-sources`, `director-brief`, `code-review`, `table-audit`), точным калькулятором `Decimal`, архивом диалогов, умным `/compact` и буферизованным рендером Markdown.
- Выбор модели (`/model <имя>`) и отображения рассуждений (`/think on|off`) выполняется внутри чата и сохраняется в `settings.json` (`0600`); команда `/settings` показывает актуальные параметры. При смене модели `profile_id = "agent"` не меняется — память, задачи и архив диалогов остаются общими.
- Флаг `--model <имя>` переопределяет модель на один запуск (не перезаписывая `settings.json`); `smith --demo` и `make demo` работают полностью офлайн без сети и ключей.

```sh
smith                                      # чат из любой папки на сохранённой модели (/model, /settings)
smith '/tasks'                             # однократная локальная команда в профиле агента
smith --model alibaba 'Сводка по файлам'   # одноразовое переопределение модели
smith --demo                               # изолированный офлайн-показ без сети и LLM
make check && make eval                    # тесты, ruff, mypy --strict и 20 сценариев
```

## Схема компонентов

```mermaid
flowchart TD
    User["CLI / Терминал / smith"] --> CLI["cli.smith_main / cli.main"]
    Models["models.toml · реестр моделей"] --> Config["config.load_profile"]
    AgentCfg["agent.toml · единый конфиг агента"] --> Config
    Settings["settings.json · модель и /think (0600)"] --> Chat
    Settings --> CLI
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
    Hooks --> Policies["policies · Date, Language, PolicyGate, Web, Memory, Skill, Files, Tasks, Approval, Telemetry"]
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
| `__main__.py`, `cli.py`, `bin/smith` | Точки входа `smith` (`cli.smith_main`: `agent.toml` + `settings.json`, общие `AGENT_ENV_DIR`/`AGENT_LOG_PATH`, многострочный pipe `read`, TTY-подтверждения, `--demo`) и `agent` (`cli.main`), авто-чат в TTY, `--model`, `--workspace`, `--profile`, `--json` |
| `chat.py`, `markdown.py` | Терминальный чат (`_ChatView`, `_ChatApp`, `Stats`): настройки внутри чата (интерактивный `/model` по номеру/имени/подстроке, `/think on\|off`, `/settings` с сохранением в `settings.json`), выход по двойному `Ctrl+C`, автовыбор доступной модели при отсутствии ключа, отделённое поле ввода (`Alt+Enter`, `Tab`, приватная ротируемая `history.jsonl` `0600`), умный `/compact` с индикатором `ctx`, превью/diff при подтверждении (`PromptSession`, `полный`/`п`), живой таймер ожидания, буферизованный рендер Markdown поверх `safe()` (многострочные таблицы с автопереходом в карточки) |
| `core.py`, `budget.py` | Ограниченный синхронный цикл задачи, атомарная резервация шагов/вызовов/токенов, очистка пустых/`null` опциональных аргументов, точные подсказки параметров при `InvalidArguments`, превалидация `ToolBatch`, учёт `TaskContext.actions` (`ActionRecord`), `ActionError` и `InvalidArguments` с блоком «Невыполненные изменения», автопереход в `final_only` при `tool_limit`, `output_limit`, `context_limit` и на последнем шаге с наблюдениями, перенос контекста незавершённого хода (`<previous_attempt>`) и свежих локальных наблюдений успешного хода (`<prior_evidence>`) в следующий запрос |
| `providers.py`, `llm.py`, `credentials.py` | Протокол модели, `Request.fit_context()` с head+tail-сжатием старых наблюдений, приоритетным сохранением последнего хода в `select_history()` и `final_only`-fallback в `core.py` перед `context_limit`, общий HTTP/1.1 keep-alive + SSE клиент с ретраями транзиентных `429`/`5xx`, привязка ключей к хостам и `O_DIRECTORY\|O_NOFOLLOW` чтение `AGENT_ENV_DIR` |
| `harness.py`, `runtime.py`, `capabilities.py` | Композиция групп (`basic`, `web`, `memory`, `skills`, `files`, `tasks`), автоматическое подключение `PolicyGate(self._tools)` в `Session`, `split(None, 1)`-разбор всех локальных команд, уведомление `on_history_restored()` при `/resume` |
| `hooks.py`, `policies.py` | Цепочка хуков: `DateHook` (только дата для KV-кэша), пассивный `LanguageHook` (переводы и CLI-команды), `PolicyGate` (`Isolation`) по метаданным `ToolSpec` (fail-closed на неизвестный инструмент), `WebPolicy` (отказы инструментов в синтезе, мягкая деградация без вымысла), `MemoryHook`, `SkillHook`, `FilesHook` (`Cached` на повтор чтения), `TasksHook`, `ApprovalHook`, `Telemetry` |
| `tools.py`, `demo.py` | Типизированный реестр `ToolSpec` (метаданные `mutating`, `reads_private`, `sends_external`, `untrusted_output`, `domain`), `Parameter(..., allow_empty=...)`, `ActionError`, `canonical_call`, рекурсивный калькулятор `Decimal` без `eval` и `DemoProvider` |
| `files.py`, `tables.py` | Песочница рабочей папки (BFS-обход `_walk_entries`, `file_list` с подстрокой/маской и глубиной до 6, подсказки при опечатках путей и слов в `file_search`, `ActionError` на промахах, `~/` в домашней папке, `O_DIRECTORY\|O_NOFOLLOW`, `flock`, `0600`, `os.link` для `create`, чтение до 2 МБ с честной построчной обрезкой и TOC до 35 заголовков, `file_patch` с удалением `new_text=""`, `.docx` на stdlib, read-only `.pdf` через `pdftotext` по stdin с лимитами 5 МБ / 2 МБ и `killpg`) и таблицы `.csv` (`utf-8`/`cp1251`), `.tsv`, `.md`, `.xlsx` (stdlib) с контекстным разбором запятых (`_infer_comma_mode`), валютами, дублями заголовков, формулами `<f>` и сверкой схемы при `append` |
| `tasks.py` | Приватный чек-лист профиля `tasks.md` (`0600`, `locked()`, 48 КБ / 200 кириллических задач, `<tasks_data>`, монотонный `next_id`, подтверждение `task_delete`), команды `/tasks`/`/task` и инструменты `task_*` |
| `web.py` | Подпроцесс `tavily-search` (минимальное окружение, лимит 4 МБ), `public_url()`, RFC 1123 `site:`, `excerpt()`, сохранение `previous_sources` прошлого хода в пределах сессии, проверка ссылок `[1]` и `has_fabricated_refs()` |
| `memory.py`, `skills.py`, `builtin_skills/` | Приватная память профиля (`SOUL.md`/`USER.md`/`MEMORY.md` с ID `[M1]`/`[U1]` + `<memory_notes>`), `memory_propose` (`add`/`edit`/`forget` с обязательной цитатой и `/accept`-диффом), навыки `SKILL.md` (`check-sources`, `director-brief`, `code-review`, `table-audit`) с ленивой загрузкой `references/*.md` через `skill_load(name, file=...)` и диагностикой пропусков в `/skills` |
| `conversation.py`, `recovery.py`, `storage.py`, `search.py` | Инкрементальный архив диалогов, `--recover` с привязкой к абсолютному пути `workspace`, приватное хранилище + `load_settings`/`save_settings` (`settings.json` `0600`), `has_secret()` с границами слов и GitHub/AWS/URL-кредами, in-memory FTS5 поиск с LRU-кэшем |
| `observability.py` | JSONL-логирование `.logs/agent.jsonl` / `AGENT_LOG_PATH` (`0600`, ротация 1 МиБ × 3, `AGENT_LOG_LEVEL`, тихий `stderr` при уровне по умолчанию `info`, `exc_type` на ошибках) и терминальная очистка `safe()` |

## Проверка и сопровождение

- `make check` — автономные юнит-тесты (`unittest`), `ruff check`, `ruff format --check`, `mypy --strict` (включая `evals/`).
- `make eval` — 20 сквозных сценариев поведения ядра и политик.
- `make retrieval-benchmark` — сравнение качества поиска FTS5 в памяти.
- `make live-eval [MODEL=alibaba|nvidia]` — ручной прогон 7 синтетических сценариев на реальной облачной модели (`evals/live_eval.py`).
- Документы: [AGENTS.md](AGENTS.md), [DESIGN.md](DESIGN.md), [docs/HOOKS.md](docs/HOOKS.md), [docs/PROVIDERS.md](docs/PROVIDERS.md), [docs/ROADMAP.md](docs/ROADMAP.md), [docs/TODO.md](docs/TODO.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/adr/README.md](docs/adr/README.md).
