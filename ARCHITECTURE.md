# Архитектура агентного движка и харнеса

## Что работает сейчас

Приложение поддерживает однократные задачи и интерактивный чат. В однократном режиме по умолчанию в роли модели работает `DemoProvider` с фиксированными правилами. Он умеет запросить вычисление или поиск по трём вымышленным вакансиям. Однократный локальный запуск не требует ключей, сети или сторонних библиотек.

Профиль [workspace](agent/workspace.toml) запускается по умолчанию командой `make chat` (`python3 -m agent chat`). Он объединяет работу с файлами, Markdown и таблицами (`.csv`, `.tsv`, `.md`, `.xlsx`), личный список задач, веб-поиск Tavily, память Markdown, навыки, архив диалогов и рендер Markdown в терминале. Для чистого веб-исследования оставлен профиль [research](docs/RESEARCH.md) (`make research`). В чате можно переключать бесплатные модели (`/model nvidia|alibaba|cloudflare`) и возвращаться к диалогу через `/resume`.

Запуск `make demo` проводит через четыре локальных запроса к калькулятору и учебному поиску вакансий. [Профиль помощника](harnesses/assistant) показывает работу с каталогом настроек, навыками и делегированием.

Из корня проекта на Linux с Python 3.11 или новее можно выполнить любую из команд.

```sh
python3 -m agent '12 × 7'
python3 -m agent --json 'вакансии Python'
printf '%s\n' 'вакансии Rust' | python3 -m agent --json
```

Проверочные примеры приведены в [описании интерфейсов](DESIGN.md). Принцип отделения движка от провайдера и инструментов зафиксирован в [ADR-0001](docs/adr/0001-local-engine.md).

## Компоненты

```mermaid
flowchart TD
    User["Аргумент или строка stdin"] --> CLI["cli.main"]
    Profile["Профиль TOML или каталог харнесса"] --> Config["config.load_profile"]
    Config --> CLI
    Walkthrough["make demo · четыре команды"] --> Chat
    CLI -->|chat| Chat["chat.chat_main"]
    Chat --> Runtime["runtime.open_session"]
    Chat -->|--recover| Recovery["recovery.Recovery · временный снимок"] --> Hooks
    CLI --> Runtime
    WSGI["api.API · HTTP v1"] --> SDK["sdk.AgentService"]
    SDK --> Auth["Проверка Grant на хосте"]
    SDK --> Audit["SQLite · квоты и аудит"]
    SDK -->|Каталог клиента и профиль| Runtime
    SDK --> Engine
    Runtime --> Session["harness.Session"]
    Runtime --> Groups["capabilities.Capability · фабрики профиля"]
    Groups -->|Хуки| Hooks
    Groups -->|Команды и подсказки| Chat
    Groups --> Web["web.Web"] --> Tavily["tavily-search"]
    Groups --> Memory["memory.Memory"] --> MD["Каталог профиля Markdown"]
    Groups --> Files["files.Workspace + tables.Tables"] --> WS["Рабочая папка (--workspace)"]
    Groups --> Tasks["tasks.Tasks"] --> MD
    Profile -->|Подсказки, навыки и стартовая память| Runtime
    Groups --> Skills["skills.Skills"] --> Registry
    Skills --> Builtin["Встроенные и профильные SKILL.md"]
    Session --> Hooks["hooks.Hooks · цепочка обработчиков"]
    Engine -->|События задачи, модели и инструментов| Hooks
    Hooks --> Policies["policies · правила профиля"]
    Policies -->|Инструкции задачи| Skills
    Policies -->|Подтверждение| Chat
    Web --> Registry
    Memory --> Registry
    Files --> Registry
    Tasks --> Registry
    Chat --> Markdown["markdown.render_markdown · FormattedText"]
    Memory --> FTS["search.search_files · SQLite FTS5 в памяти"]
    Archive -->|/recall| FTS
    Session --> History["conversation.History · последние пары и выдержки"]
    Session -->|Чат с sessions| Archive["conversation.Archive"] --> MD
    Policies -->|Сверка ссылок| Web
    Policies -->|Контекст| Memory
    Session -->|Локальные команды и сброс| Groups
    Groups --> Basic["basic · калькулятор и учебный поиск"] --> Registry
    Chat --> Engine
    Compatible -->|SSE| Chat
    Context -->|Метрики решений| Chat
    Engine --> Context["TaskContext · бюджет и наблюдения"]
    Context --> Hooks
    Hooks -->|AGENT_TRACE=1| Trace["trace.TraceHook"] --> Run["runs/id/trajectory.json"]
    Hooks -->|after_tool| Chat
    Eval["make eval · изолированные сценарии"] --> Runtime
    Eval --> Engine
    CLI --> Engine["core.run_task"]
    Engine -->|Контекст и права| Session
    Session --> Registry["tools.Registry"]
    Session -->|После before_model| Budget["Request.fit_context · общий лимит символов"]
    Budget --> Engine
    Engine -->|Request| Provider["providers.Provider"]
    Provider -->|ModelResponse| Engine
    Provider -.-> Demo["demo.DemoProvider"]
    Provider -.-> Compatible["OpenAICompatibleProvider"] --> API["Сервер Chat Completions"]
    Runtime --> Credentials["credentials · окружение или AGENT_ENV_DIR"]
    Chat --> Credentials
    Credentials --> Compatible
    Compatible --> Nvidia["NVIDIAProvider"] --> NIM["NVIDIA NIM"]
    Engine -->|Проверенный вызов| Tool["tools.Tool"]
    Tool -->|Результат| Engine
    Engine -->|Result| CLI
    CLI --> Output["Текст или JSON"]
    CLI --> Log["observability"]
    Engine --> Log
```

| Модуль в `agent/` | Ответственность |
| --- | --- |
| `__main__.py`, `cli.py` | Точка входа, журналирование запуска, выбор профиля и `--workspace`, локальная проверка команд, ограничение stdin, создание сессии и безопасный вывод результата |
| `config.py`, `default.toml` | Загрузка одиночного TOML через `read_md` или [папки харнесса](docs/adr/0011-bundle.md), проверка инструкций, разрешений, границ лимитов и runtime-пути `workspace` |
| `chat.py`, `markdown.py` | Терминальный чат `prompt_toolkit` (по умолчанию `workspace.toml` с файлами, таблицами, задачами, интернетом, памятью и архивом), `--workspace`, отделённое поле ввода с `Alt+Enter`, пресеты `--model`/`/model` (`nvidia`/`alibaba`/`cloudflare`), рендер Markdown поверх `safe()` (заголовки, таблицы, код, списки, `Источники`), живой вывод размышлений курсивом (`emit_reasoning`), модель в панели usage, закрытие `provider.close()`, освобождение `Recovery` и статистика |
| `credentials.py` | Чтение разрешённых ключей через `O_DIRECTORY\|O_NOFOLLOW` с привязкой зарезервированных имён и блокировкой `TAVILY_API_KEY`/системных env без экспорта |
| `nvidia.py`, `nvidia.toml`, `local.toml`, `alibaba.toml`, `cloudflare.toml` | [Общий клиент Chat Completions](docs/adr/0012-compatible.md), HTTP/1.1 keep-alive (с дочитыванием хвоста chunked SSE и проверкой `response.isclosed()`), `ensure_ascii=False`, реальный wall-clock дедлайн, сборка и нормализация вызовов (Workers AI, `stop`+`tool_calls`, разреженные индексы) из JSON и SSE, сохранение `usage`/`reasoning_chars` при ошибках и причины остановки |
| `harness.py` | Одна сессия на профиль, единая маршрутизация локальных команд с разбором по пробельным символам Unicode, очистка архива при `/forget` и сборка запроса |
| `skills.py`, `builtin_skills/` | Каталог SKILL.md с проверкой на невидимые символы/block-скаляры и подключение инструкции к задаче по [ADR-0007](docs/adr/0007-skills.md) |
| `conversation.py` | Инкрементальный архив диалога с нормализацией `\r\n`/`\r`, stat-кэш `revision`, перезапись при `/forget` и ограничение истории для модели |
| `storage.py` | Приватный каталог профиля (`O_DIRECTORY\|O_NOFOLLOW` + `fchmod`), чтение Markdown, линейный ReDoS-безопасный фильтр `SECRET`/`has_secret`, блокировка с дедлайном и атомарная замена |
| `hooks.py` | [Контекст задачи и события сеанса](docs/HOOKS.md), порядок обработчиков, запрос подтверждения и кеш |
| `policies.py` | Телеметрия, дата, рамка `<user_memory_data>`, подтверждение веб-вызовов при наличии памяти/истории/навыка/прочитанных файлов или задач, `FilesHook`/`TasksHook` с защитой от непрямой инъекции из веба и файлов, раздельные лимиты `web_search`/`web_extract`, `final_only` при `citation_retry` и сохранение результатов инструментов при синтезе |
| `core.py` | Цикл выполнения, атомарная резервация бюджета шага и пакета, каноническая защита `mutating`-вызовов от повтора до запуска, мягкий отказ внутри `ToolBatch`, учёт `usage` при сбоях и причина остановки |
| `providers.py` | Протокол модели, структуры решений, перенос `usage` в `ProviderFailure` и общий бюджет текста запроса после обработки хуками |
| `tools.py` | Реестр действий, проверка прав, флаг `mutating`, `canonical_call`, типизированные параметры и общая JSON Schema для провайдеров |
| `demo.py` | Имитатор модели, калькулятор с `localcontext(prec=28)` и нормализацией `-0` и поиск по синтетическим данным |
| `runtime.py` | Выбор фабрик по профилю, проверка разрешений и освобождение ресурсов сессии |
| `capabilities.py` | Контракт расширения, встроенные группы `basic`, `web`, `memory`, `skills`, `files`, `tasks`, `learning` и `subagents` |
| `files.py`, `tables.py` | Песочница рабочей папки (`O_DIRECTORY\|O_NOFOLLOW`, запрет скрытых путей/секретов/симлинков/hardlink, `has_secret`, `<file_data>`, лимиты 128 КБ), чтение/поиск/запись/правка Markdown и текста, чтение и точные `Decimal`-агрегации `.csv`/`.tsv`/`.md`/`.xlsx` (stdlib `zipfile`+XML с защитой от zip-bomb и XXE) и запись таблиц с нейтрализацией CSV-формул |
| `tasks.py` | Приватный чек-лист профиля `tasks.md` (`0600`, `locked()`, `<tasks_data>`, `has_secret`), локальные команды `/tasks`/`/task` и инструменты `task_list`/`task_add`/`task_update`/`task_delete` |
| `workspace.toml`, `research.toml` | Универсальный профиль чата (`web`, `memory`, `skills`, `files`, `tasks`, `calculate`, `confirm_tools` для записи) и исследовательский профиль (`web`, `memory`, `skills`, `calculate`) |
| `trace.py` | Отбор безопасных метаданных попыток и сохранение траектории задачи с ротацией `runs/` (`AGENT_TRACE_MAX_RUNS`) |
| `observability.py` | Формат событий, общая очистка вывода терминала `safe()` с нормализацией пробелов Unicode `Zs` (`\u00a0`, `\u202f` и др.) в обычный пробел, права `0700`/`0600` (`O_NONBLOCK`, `st_nlink==1`) и ротация журнала приложения |
| `budget.py`, `sdk.py`, `api.py` | Потокобезопасный общий бюджет без мутации `token_cap`, SDK v1 с SQLite WAL, O(1)-таблицей `daily_usage` (триггеры + миграция), защитой `reconcile()` и глобальным `running`; WSGI-адаптер с pre-auth проверкой |

## Как проходит запрос «вакансии Python»

```mermaid
sequenceDiagram
    participant C as CLI
    participant E as Движок
    participant H as Сессия и реестр
    participant K as Хуки
    participant P as DemoProvider
    participant T as search_demo_jobs
    C->>E: Задача и сессия
    E->>K: on_task_start
    E->>H: Собрать контекст
    H->>K: before_model
    H-->>E: История, инструкции, разрешённые инструменты
    E->>P: Первый запрос
    P-->>E: Найти учебные вакансии по слову Python
    E->>K: after_model
    E->>H: Проверить права профиля
    alt Вызов разрешён и есть бюджет
        H-->>E: Инструмент
        E->>K: before_tool, разрешение и проверка аргументов
        E->>T: Строка поиска и остаток времени
        T-->>E: Два совпадения
        E->>K: after_tool
        E->>H: Дополнить контекст результатом
        H->>K: before_model
        H-->>E: Запрос с результатом поиска
        E->>P: Второй запрос
        P-->>E: Итоговый текст
        E->>K: after_model
        E->>H: Запомнить вопрос и ответ
        E->>K: on_task_end
        E-->>C: Ответ и счётчики
    else Отказ в доступе
        H-->>E: Инструмент запрещён
        E->>K: on_task_end
        E-->>C: forbidden_tool
    end
```

Пустой ввод не запускает хуки задачи. Один шаг соответствует одному обращению к провайдеру. У каждого вызова в пакете есть отдельный результат. Адаптер группирует их по шагу и связывает с исходным сообщением через идентификаторы. Если модель сразу даёт ответ, вызов инструмента не нужен. Если для обработки результата не осталось шага, движок завершает задачу до запуска инструмента. Новый процесс начинает с пустой историей. В Python можно повторно передать тот же объект `Session` в `run_task`.

## Интеграции и хранение

Облачный режим реализован через `Provider` ([ADR-0002](docs/adr/0002-nvidia.md)). Устройство веб-профиля описано в [ADR-0005](docs/adr/0005-research.md). Архив сессий отделён от долговременной памяти по [ADR-0006](docs/adr/0006-sessions.md). Подтверждения инструментов реализованы через [ADR-0009](docs/adr/0009-hooks.md). Ограничения [восстановления задач](docs/RESEARCH.md#продолжение-прерванной-задачи) и [защиты повторных запросов](docs/SERVICE.md) описаны отдельно.

## Проверка и сопровождение

`make check` запускает автономные тесты, Ruff и строгую проверку типов mypy. При изменении структуры модулей обновляем схемы вместе с кодом. Цель `make graphs` пока не настроена.

- [Правила проекта](AGENTS.md)
- [Реестр решений](docs/adr/README.md)
- [Стратегия HARNESS²](docs/HARNESS2.md)
- [Аудит безопасности и надёжности (27.12.2026)](docs/reviews/2026-12-27-security-review.md)
- [Открытые вопросы и аудит среды](docs/TODO.md)

## Сравнение профилей

`probe.py` запускает базовый профиль и варианты через обычный runtime. `budget.py` задаёт общие лимиты. Описание метрик и каталога отчёта находится в [PROBE.md](docs/PROBE.md).

```mermaid
flowchart LR
    CLI --> Probe --> Workers[ThreadPoolExecutor]
    Workers --> Sessions[Изолированные сессии] --> Core[run_task]
    Core --> Budget
    Core --> TraceHook --> Diff[diff_runs] --> Report[report.json]
```

В режиме улучшения `improve.py` вызывает Probe для исходного профиля, двух независимых вариантов и итоговой сборки. Editor и Composer используют тот же интерфейс Provider с пустым списком инструментов.

```mermaid
flowchart LR
    H0 --> Editor --> inv --> Compare
    Editor --> dom --> Compare
    Compare --> Composer --> Replay
    Replay -->|Подтверждено| Export[Hprime/bundle]
    Replay -->|Нет выигрыша| Baseline[Оставить H0]
```

`learning.py` отделяет черновики от библиотеки подтверждённых фрагментов.

```mermaid
flowchart LR
    LearningHook --> Staging -->|/probe| Probe
    Probe --> Reflector --> Experience[EXPERIENCE.md и fragments]
    Experience --> FTS5 --> Editor
```

Модуль `subagents.py` регистрирует способность subagents для одного уровня вложенности.

```mermaid
flowchart LR
    Parent[run_task] --> Delegate --> Role[Профиль роли] --> Child[Дочерний run_task]
    Parent --> Budget
    Child --> Budget
    Child --> ParentPolicy --> Reports
```

`external.py` подключает проверенные программы из каталога хоста. Для дочерних ролей перед вызовом инструмента также действуют проверки родителя.

```mermaid
flowchart LR
    Config[hooks.toml] --> ExternalHook
    Host[AGENT_HOOKS_DIR] --> ExternalHook
    ExternalHook -->|JSON stdin| Process[Доверенная программа]
    Process -->|JSON stdout| ExternalHook --> Verdict
```

`study.py` объединяет роли на уровне приложения. `tests/benchmark.py` использует тот же механизм на контролируемых примерах.

```mermaid
flowchart LR
    Study --> Layer[Группа ролей] --> Session --> Core[run_task]
    Core --> Results[Список Result] --> Check[Проверка или голосование]
    Results --> Next[Следующая группа]
    Check --> Metrics[Отчёт]
```

`routing.py` выбирает стратегию эксперимента по отчёту и контролирует запасную попытку.

```mermaid
flowchart LR
    Benchmark --> Choose --> Router
    Router --> Cache
    Router --> Study --> Budget
    Router -->|Если задан запасной профиль| Fallback --> Budget
```

Команда `/cite` в MemoryCapability получает один адрес из таблицы Web текущей сессии. После успешного изменения факта MemoryCapability передаёт прежний текст в Session.forget_context для выборочной очистки истории. Модель может только предложить запись с цитатой для локального подтверждения.

Request.select_history используется при ограничении символов в Session и при расчёте резерва в Budget. Хук Role помечает результаты коллег и фрагменты документа как обязательные. При переполнении выполнение останавливается до обращения к провайдеру.

Автономный стенд tests/test_retrieval.py выполняет сценарий RAG через run_task, Memory и временную базу FTS5 в отдельном хранилище. Два контрольных алгоритма работают с теми же учебными записями внутри теста.

Команды make model-smoke и make compare-models используют CLI study. Для каждого сравниваемого состава создаются отдельные Study и Router, у которых один Budget. Отчёт сохраняется в каталоге studies первого профиля и содержит метрики без текстов.

Web хранит номера проверенных ссылок до следующего вопроса. Probe использует их для отделения приложения источников от текста ответа. Проверка сохранения результата в improve.preserves общая для экспорта Hprime и записи в Reflector.

При остановке из-за квоты или авторизации run_task сообщает причину в общий Budget. Ожидающие исполнители Study и Probe получают её при следующем резервировании до вызова провайдера или инструмента. У независимых запросов SDK собственные бюджеты.

В адаптере agent/nvidia.py изолированы особенности формата истории Llama 3.3 на Workers AI и её потоковых числовых фрагментов. Общее ядро и формат Observation едины для трёх облачных сервисов. Фактические результаты приведены в [отчёте о прогонах](docs/STUDY.md#облачная-проверка-27-декабря-2026).
