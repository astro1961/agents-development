# Архитектура агентного движка и харнеса

## Что работает сейчас

Приложение поддерживает однократные задачи и интерактивный чат. В однократном режиме по умолчанию в роли модели работает `DemoProvider` с фиксированными правилами. Он умеет запросить вычисление или поиск по трём вымышленным вакансиям. Однократный локальный запуск не требует ключей, сети или сторонних библиотек.

Профиль [research](docs/RESEARCH.md) запускается командой `make research`. Он объединяет NVIDIA, поиск Tavily и редактируемую память Markdown. В чате можно вернуться к диалогу через `/resume`.

Профили [магазина освещения «Люмен»](docs/MARKETPLACE.md) добавляют десять отчётов по учебным данным WB и Ozon. Запуск `make demo` проводит через четыре локальных запроса. Для диалога с NVIDIA используйте `make analyst`.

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
    Memory --> FTS["search.search_files · SQLite FTS5 в памяти"]
    Archive -->|/recall| FTS
    Session --> History["conversation.History · последние пары и выдержки"]
    Session -->|Чат с sessions| Archive["conversation.Archive"] --> MD
    Policies -->|Сверка ссылок| Web
    Policies -->|Контекст| Memory
    Session -->|Локальные команды и сброс| Groups
    Groups --> DemoDB["Два DemoShop → SQLite в памяти"]
    DemoDB --> Reports["Reports одной компании"]
    Reports -->|Разрешённые отчёты| Registry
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
| `__main__.py`, `cli.py` | Точка входа, журналирование запуска, выбор профиля, создание сессии и вывод результата |
| `config.py`, `default.toml` | Загрузка одиночного TOML или [папки харнесса](docs/adr/0011-bundle.md), проверка инструкций, разрешений и лимитов |
| `chat.py` | Цикл prompt_toolkit, сессия, команды, безопасный вывод текста и статистика в памяти |
| `credentials.py` | Чтение одного разрешённого значения для выбранного облака без экспорта в окружение |
| `nvidia.py`, `nvidia.toml`, `local.toml`, `alibaba.toml`, `cloudflare.toml` | [Общий клиент Chat Completions](docs/adr/0012-compatible.md), настройки генерации, сборка пакетных вызовов из JSON и SSE, учёт токенов и причины остановки |
| `harness.py` | Одна сессия на профиль, изолированная история завершённых задач и сборка запроса |
| `skills.py`, `builtin_skills/` | Каталог SKILL.md и подключение инструкции к задаче по [ADR-0007](docs/adr/0007-skills.md) |
| `conversation.py` | Архив диалога, восстановление и ограничение истории для модели |
| `storage.py` | Приватный каталог профиля, чтение Markdown, проверка сигнатур секретов для хранения и поиска, блокировка и атомарная замена |
| `hooks.py` | [Контекст задачи и события сеанса](docs/HOOKS.md), порядок обработчиков, запрос подтверждения и кеш |
| `policies.py` | Телеметрия, дата, доступ к сети и заметкам, выбор навыка, проверка веб-ответа и подтверждение действий |
| `core.py` | Цикл выполнения, общий срок, счётчики, проверка повторов и причина остановки |
| `providers.py` | Протокол модели, структуры решений и общий бюджет текста запроса после обработки хуками |
| `tools.py` | Реестр действий, проверка прав, типизированные параметры и общая JSON Schema для провайдеров |
| `demo.py` | Имитатор модели, калькулятор и поиск по синтетическим данным |
| `runtime.py` | Выбор фабрик по профилю, проверка разрешений и освобождение ресурсов сессии |
| `capabilities.py` | Контракт расширения и регистрация встроенных групп. Здесь подключаются веб, память, навыки и отчёты магазина |
| `web.py` | Запуск Tavily, проверка литералов IP и адресов страниц, выбор фрагментов, нумерация и проверка ссылок |
| `search.py` | Полнотекстовый поиск по строкам Markdown, ранжирование и выдача соседних строк в пределах документа |
| `memory.py` | Чтение профиля, локальные правки Markdown, предложения и поиск в заметках |
| `research.toml` | Наборы web, memory и skills, калькулятор и лимиты исследования |
| `marketplace/store.py`, `marketplace/sample.py` | Контракт снимка, две учебные витрины, SQLite и выборки по компании |
| `marketplace/analytics.py`, `marketplace/tools.py` | Оборот, маржинальная прибыль, расходы по артикулам, запасы и привязка отчётов к реестру |
| `trace.py` | Отбор безопасных метаданных попыток и сохранение траектории задачи в каталоге профиля |
| `observability.py` | Формат событий, права и ротация журнала приложения |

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

## Следующие подключения

После получения кабинетов планируется сверить данные WB и Ozon с отчётами продавца и подключить адаптеры чтения. Порядок перехода описан в [руководстве](docs/MARKETPLACE.md).

Облачный режим реализован через `Provider` ([ADR-0002](docs/adr/0002-nvidia.md)). Устройство веб-профиля описано в [ADR-0005](docs/adr/0005-research.md). Архив сессий отделён от долговременной памяти по [ADR-0006](docs/adr/0006-sessions.md). Подтверждения инструментов реализованы через [ADR-0009](docs/adr/0009-hooks.md). Возобновление незавершённых задач и защита от повторной отправки остаются в [дорожной карте](docs/ROADMAP.md).

## Проверка и сопровождение

`make check` запускает автономные тесты, Ruff и строгую проверку типов mypy. При изменении структуры модулей обновляем схемы вместе с кодом. Цель `make graphs` пока не настроена.

- [Правила проекта](AGENTS.md)
- [Реестр решений](docs/adr/README.md)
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

[Сводка директора](docs/MARKETPLACE.md#вопросы-на-решение-директора) реализована отдельной точкой входа marketplace.brief с тем же источником, что и отчёты чата.

```mermaid
flowchart LR
    Sample[sample_reports] --> Items --> Brief[weekly]
    Brief --> JSON
    Brief -->|stage| Reviews[Локальная очередь] --> Director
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
