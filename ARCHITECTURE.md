# Архитектура личного агента (v2)

## Обзор

Приложение — компактный терминальный и CLI-агент на Python 3.11+ с единственной runtime-зависимостью (`prompt-toolkit`). Архитектура v2 строится вокруг **единой ленты сообщений `Transcript` (`messages[]`)**, простого ReAct-цикла с возвратом ошибок инструментов модели и единого охранного модуля `guard.py` (`PermissionGate` + `build_system_prompt`), разделяя **реестр моделей** ([agent/models.toml](agent/models.toml)), **единую конфигурацию агента** ([agent/agent.toml](agent/agent.toml)) и **сохранённые настройки чата** (`profiles/agent/settings.json`):

- `smith` (симлинк `~/.local/bin/smith` → `bin/smith`), `make chat` или `python3 -m agent chat` запускают универсального ассистента из любой рабочей папки с файлами, Markdown, `.docx`, `.pdf`, таблицами (`.csv`, `.tsv`, `.md`, `.xlsx`), задачами, веб-поиском Tavily, памятью Markdown, навыками (`check-sources`, `director-brief`, `code-review`, `table-audit`, [`visual-design`](agent/builtin_skills/visual-design/SKILL.md)), точным калькулятором `Decimal`, архивом диалогов, умным `/compact` и буферизованным рендером Markdown.
- Выбор модели (`/model <имя>`) и отображения рассуждений (`/think on|off`) выполняется внутри чата и сохраняется в `settings.json` (`0600`); команда `/settings` показывает актуальные параметры. При смене модели `profile_id = "agent"` не меняется — память, задачи, транскрипт и архив диалогов остаются общими.
- Флаг `--model <имя>` переопределяет модель на один запуск (не перезаписывая `settings.json`); `smith --demo` и `make demo` работают полностью офлайн без сети и ключей.

```sh
smith                                      # чат из любой папки на сохранённой модели (/model, /settings)
smith '/tasks'                             # однократная локальная команда в профиле агента
smith '/agenda'                            # сводка по срокам без вызова модели
smith --model gemini 'Вычисли 27*8'       # Gemini 3.1 Flash-Lite на один запуск
smith --model alibaba 'Сводка по файлам'   # одноразовое переопределение модели
smith --demo                               # изолированный офлайн-показ без сети и LLM
make check && make eval                    # тесты, ruff, mypy --strict и 20 сценариев
```

## Схема компонентов

```mermaid
flowchart TD
    User["CLI / Терминал / smith"] --> CLI["cli.smith_main / cli.main"]
    Models["models.toml · реестр провайдеров и моделей"] --> Config["config.load_registry / load_profile"]
    AgentCfg["agent.toml · единый конфиг агента"] --> Config
    Settings["settings.json · модель, /image-model и /think (0600)"] --> Chat
    Settings --> CLI
    Config --> CLI
    CLI -->|chat| Chat["chat._ChatApp"]
    Chat -->|TTY| Split["ui.layout.Cockpit · Контур"]
    Chat -->|--classic или поток| Linear["chat._ChatView"]
    Split --> State["ui.state · лента, план и метрики"]
    Split --> Complete["ui.completer.SmithCompleter"] --> Files
    Split --> Modal["ui.modals · подтверждения и выбор"]
    Linear -->|предпросмотр| Modal
    State --> Tasks
    State --> Files
    Split -->|последовательный поток| Dispatch["chat._dispatch"]
    Linear --> Dispatch
    Dispatch --> Engine["core.run_task"]
    Engine -->|TaskEvents| State
    Split --> Markdown["markdown.render_markdown"]
    Linear --> Markdown
    Markdown --> Palette["ui.theme"]
    Split --> Palette
    CLI --> Runtime["runtime.open_session"]
    Chat --> Runtime
    Runtime --> Session["harness.Session"]
    Runtime --> Caps["capabilities.Capability"]
    Caps --> Web["web.Web"] --> Tavily["tavily-search"]
    Caps --> Memory["memory.Memory + Note"] --> ProfileDir
    Web -->|URL из /sources для /cite и /verify| Memory["Профиль · Markdown (0700/0600)"]
    Caps --> Graphics["graphics.Graphics"] --> Files
    Graphics --> Generation["image_generation.generate · HTTPS"] --> AI["cloudflare_run / gemini_interactions"]
    Graphics --> Raster["raster.normalize_png · ImageMagick 7"]
    Graphics --> Drawing["drawing + chart_image"] --> Render["rsvg-convert · PNG"]
    Caps --> Tasks["tasks.Tasks"] --> ProfileDir
    Chat -->|при входе в интерактивный чат| Tasks
    Tasks --> Schedule["schedule.Schedule · расчёт дат"]
    Tasks --> Claims["reminders.json · отметки показа"] --> ProfileDir
    Split -->|в простое| Tasks
    Tasks --> Agenda["agenda.json · время и дата показа"] --> ProfileDir
    Caps --> Skills["skills.Skills"] --> Builtin["builtin_skills / SKILL.md"]
    Chat -->|/find без модели| Files
    Caps --> Files["files.Workspace + tables.Tables"] --> WS["Рабочая папка (--workspace)"]
    Caps --> Basic["demo.basic_tools · AST Decimal calculate"]
    Memory --> FTS["search.search_files · SQLite FTS5 :memory:"]
    Archive -->|/recall| FTS
    Session --> Transcript["conversation.Transcript (messages[])"]
    Session -->|chat + sessions| Archive["conversation.Archive"] --> ProfileDir
    Session --> Guard["guard.PermissionGate + build_system_prompt"]
    Session --> Registry["tools.Registry"]
    CLI --> Engine
    Engine --> Batch["batch.BatchTracker"]
    Batch --> Transcript
    Batch -.->|TaskEvents · план и итоги пакета| Chat
    Engine --> Checkpoint["checkpoint.TurnCheckpoint + Checkpoint + Receipt"]
    Checkpoint -->|проверка файла или таблицы| Files
    Checkpoint -->|версия списка| Tasks
    Engine -->|состояние прерванного хода| Archive
    Archive -->|/resume| Checkpoint
    Eval["evals.live_eval · context"] --> Scenario["evals.context_eval · 7 временных файлов"]
    Report["evals.live_eval · report"] --> ReportTest["evals.report_eval · CSV и перезапуск"]
    ReportTest --> Session
    ReportTest --> Engine
    GraphicsEval["evals.live_eval · graphics"] --> GraphicsTest["evals.graphics_eval · PNG, контраст и обрезка"]
    GraphicsTest --> Session
    GraphicsTest --> Engine
    Scenario --> Session
    Scenario --> Engine
    SSE["evals.tool_eval · periods, quality и парные проверки"] --> Engine
    SSE -->|явный пресет и SSE| Provider
    Engine --> Budget["budget.Budget"]
    Budget -->|при лимите токенов| PayloadSize["llm.payload_size"]
    PayloadSize --> DefinitionSize["tools.ToolSpec.function_bytes"]
    Engine --> Provider["providers.Provider"]
    Provider -.-> Measure["context_eval._Measured · размер JSON и usage"]
    Measure --> Replay["context_eval._Replay · без сети"]
    Measure --> LLM
    Provider -.-> Demo["demo.DemoProvider"]
    Provider -.-> LLM["llm.OpenAICompatibleProvider · openai_chat"]
    Credentials["credentials · реестр + env / AGENT_ENV_DIR"] --> LLM
    Credentials --> Generation
    CLI -->|/local| Ollama["ollama.Ollama"]
    Chat -->|/local| Ollama
    LLM -->|проверка модели| Ollama
    Ollama -->|метаданные /api| LocalServer["Сервер Ollama"]
    LLM -->|генерация /v1/chat/completions| LocalServer
    CLI --> Log["observability · AGENT_LOG_PATH / .logs/agent.jsonl (0600)"]
    Engine --> Log
```

## Карта модулей (`agent/`)

| Модуль | Ответственность |
| --- | --- |
| `models.toml`, `agent.toml` | Единый реестр провайдеров, чат-моделей, генераторов изображений и `[defaults]` ([ADR-0028](docs/adr/0028-provider-model-registry.md)) и компактная конфигурация агента (`model = "default"`, инструкции, `toolsets`, `confirm_tools`, `limits`) |
| `config.py` | Загрузка и строгая валидация `models.toml` (`load_registry`, `load_models`, `ProviderConfig`, `ImageModelConfig`, `Model` с обязательным `name`) и профиля агента (`read_builtin_text` для ресурсов пакета, `read_md` для пользовательских профилей), `apply_model()`, `demo_profile()` |
| `__main__.py`, `cli.py`, `bin/smith` | Точки входа `smith` (`cli.smith_main`: `agent.toml` + `settings.json`, общие `AGENT_ENV_DIR`/`AGENT_LOG_PATH`, многострочный pipe `read`, TTY-подтверждения, `--demo`) и `agent` (`cli.main`), авто-чат в TTY, `--model`, `--workspace`, `--profile`, `--json` |
| `chat.py`, `markdown.py`, `charts.py`, `images.py` | Диспетчер команд, провайдер, настройки, `Stats`, приватная история ввода, `/compact`, линейный `_ChatView`, общий рендер Markdown, декартовы графики Брайля для блоков ```` ```chart ```` и встроенный вывод локальных изображений (`![alt](file.png)` и `/view`: Kitty Unicode Placeholders `U+10EEEE` в Ghostty/Kitty + TrueColor `chafa` / карточка в остальных терминалах). Единая точка вызова `run_task` в обоих режимах |
| `ui/layout.py`, `ui/state.py` | Полноширинный [Cockpit](docs/adr/0025-cockpit-split.md) на `prompt-toolkit`: лента сообщений, единый переключатель мыслей и шагов (`Ctrl+O` / `/think`), компактный блок плана над вводом, контекстные клавиши, нижняя строка состояния с моделью, режимом и метриками, прокрутка и один фоновый поток с очередью |
| `ui/completer.py`, `ui/modals.py`, `ui/theme.py` | Контекстные подсказки команд и путей из разрешённых метаданных, выбор стрелками, общий предпросмотр действий с diff и SHA-256, палитра и `NO_COLOR` |
| `core.py`, `budget.py` | Отказ от записи действует на один ход для того же пути через все файловые инструменты. Путь нормализует `Workspace`. Простой синхронный ReAct-цикл прямо поверх `session.transcript`: атомарная резервация шагов/вызовов/токенов, очистка опциональных аргументов, возврат recoverable-ошибок (`InvalidArguments`, `RejectedArguments`, `ActionError`, неизвестный инструмент, отказ подтверждения, дубль вызова, `ToolFailure`) как `role: "tool"` (`error=True`), гарантия закрытия висящих `tool_calls` при прерывании, проверка схем и резерв пакета с шагом для ответа до мутаций, уникальные ID вызовов, контроль дедлайна после ответа, запрет действий при `final_only`, блок «Невыполненные изменения», автопереход в `final_only` (3 ошибки подряд, последний шаг, `context_limit`, `output_limit`), одна попытка исправления неверных ссылок в режиме без инструментов |
| `batch.py` | ID вызовов в пределах диалога, ответы инструментов в ленте, статусы плана и завершение прерванного пакета. Прямой `/search` использует тот же порядок записи в ленту |
| `checkpoint.py` | [Восстановление прерванного хода](docs/adr/0019-interrupted-writes.md). Отпечатки рабочей папки и операций, проверка записанных данных через `Workspace` и `Tasks`, сводка для архива. `Session` проверяет состояние до переключения чата, `run_task` проверяет его при продолжении и пропускает совпадающие записи |
| `guard.py` | Единый модуль безопасности и сборки промпта (заменяет удалённые `hooks.py` и `policies.py`): `PermissionGate` по метаданным `ToolSpec` (fail-closed на неизвестный инструмент, изоляция `memory`↔`web`, сессионный taint приватных данных, подтверждения `confirm_tools`/мутаций после веба/задач после недоверенного чтения), `build_system_prompt()` (дата, рабочая папка `~`, `SOUL.md`, `<user_memory_data>`, навыки), `Deny`, `Approval`, `TaskEvents` |
| `ollama.py` | Проверка модели и инструментов через `/api/show`. Команда `/local` также запрашивает `/api/tags` и `/api/ps`. Параметры локального пресета валидирует `config.py`. `Session.last_local_usage` содержит вход и резерв последнего запроса текущей модели. |
| `providers.py`, `llm.py`, `credentials.py` | Протокол модели, `Message`, `group_turns()`, `Request.fit_context()`, общий транспорт `OpenAICompatibleProvider` для всех `openai_chat` провайдеров с управлением особенностями через флаги реестра (`thinking_style`, `single_tool_call`, `thought_signature`, `numeric_workaround`), HTTP/1.1 keep-alive + SSE с ретраями `429`/`5xx`, сборка параллельных вызовов по ID, динамическая привязка ключей и `AGENT_ENV_DIR` к нормализованным `base_url` из встроенного `models.toml` (`O_DIRECTORY\|O_NOFOLLOW`) |
| `harness.py`, `runtime.py`, `capabilities.py` | Композиция групп (`basic`, `web`, `memory`, `skills`, `files`, `graphics`, `tasks`, `plan`), общий построитель провайдера `build_provider()`/`provider_for()`, `Session` (`Transcript`, `PermissionGate`, `Archive`, `Registry`, `sync_image_tool()`), условная регистрация `image_generate` только при наличии ключей и `magick` с учётом `confirm_tools` |
| `tools.py`, `demo.py` | Типизированный реестр `ToolSpec` (метаданные `mutating`, `reads_private`, `sends_external`, `untrusted_output`, `domain`), `Parameter` с настройками `allow_empty` и `omit_blank`, `ActionError`, `canonical_call`, рекурсивный калькулятор `Decimal` без `eval` и `DemoProvider` |
| `files.py`, `tables.py` | Песочница рабочей папки (BFS `_walk_entries`, `file_list` с подстрокой/маской до глубины 6, общий обход выбранных папок в `/find` и `file_search`, единое извлечение строк текста, PDF и DOCX для поиска и `file_read`, подсказки похожих слов в `file_search`, проверка фильтров до обхода, `ActionError` на промахах, `~/` в домашней папке, защита чувствительных путей `.env`/`.key`/`.pem`/`id_rsa`/`credentials.json`, `O_DIRECTORY\|O_NOFOLLOW`, `flock`, `0600`, `os.link` для `create`, `has_secret()` на записи, маскирование чувствительных строк и блоков ключей через `storage.mask_secrets()` до передачи модели, чтение до 2 МБ с построчной обрезкой и TOC, `file_patch` с удалением `new_text=""`, `.docx` на stdlib с извлечением текста и созданием нового документа через `file_write` после подтверждения, read-only `.pdf` через `pdftotext` по stdin) и таблицы `.csv` (`utf-8`/`cp1251`), `.tsv`, `.md`, `.xlsx` (stdlib) с контекстным разбором запятых, валютами, дублями заголовков, формулами `<f>` и сверкой схемы при `append` |
| `schedule.py` | [Повторения и напоминания](docs/adr/0026-task-schedules.md). Календарная арифметика, проверка расписаний и разбор комментариев. `Tasks` отвечает за блокировку, запись обоих экземпляров и отдельную отметку доставки. |
| `image_generation.py` | [Внешняя генерация](docs/PROVIDERS.md#генерация-изображений) по протоколам `cloudflare_run` и `gemini_interactions`. Единый резолвер (`settings.image_model` → бесплатная `image_model` пресета → `defaults.image_model`) до `confirm()`, валидация `aspect_ratio`, многострочные промпты, выбор последнего изображения, именованные ключи и хосты из реестра. |
| `graphics.py`, `drawing.py`, `chart_image.py`, `raster.py` | [Графика](docs/adr/0027-graphics.md). Схема объекта `spec` для модели, преобразование в строку на границе `llm.py`, валидация JSON, сборка SVG из разрешённых элементов, рендер PNG и публикация через общий `Workspace`. |
| `tasks.py`, `plan.py` | Приватный чек-лист личных дел профиля `tasks.md` (`0600`, `locked()`, до 48 КБ и 200 задач, `<tasks_data>`, монотонный `next_id`, подтверждение `task_delete`), команды `/tasks`, `/task` и инструменты `task_*` + [сводка](docs/adr/0024-agenda.md) `/agenda`; отдельно — сессионный in-memory чеклист выполнения сложной задачи `WorkPlan` (`plan_update`, `/plan`, `/plan clear`, до 10 шагов, живой прогресс в инспекторе, сброс на `/new`) |
| `web.py` | Подпроцесс `tavily-search` (минимальное окружение, лимит 4 МБ), `public_url()`, RFC 1123 `site:`, `excerpt()`, сохранение списка `sources` на время сессии (сброс на `/new`/`/private`) с явными `URL:` в ответах инструментов, проверка номеров и URL по `current_ids` текущего хода в том числе при отказе до сети (`requested` отделён от `used`), проверка декодированных строк в JSON без добавления служебного текста, дополнение списка ссылок |
| `memory.py`, `skills.py`, `builtin_skills/` | Приватная память профиля (`SOUL.md`/`USER.md`/`MEMORY.md` с ID `[M1]`/`[U1]` + `<memory_notes>`). [Note](docs/adr/0020-memory-sources.md) разбирает Markdown и отделяет источник и дату проверки от текста. `MemoryCapability` выбирает адрес из текущих `Web.sources` для `/cite` и `/verify`. Предложения `memory_propose` (`add`/`edit`/`forget` с обязательной цитатой и `/accept`-диффом), навыки `SKILL.md` (`check-sources`, `director-brief`, `code-review`, `table-audit`) с ленивой загрузкой `references/*.md` через `skill_load(name, file=...)` и диагностикой пропусков в `/skills` |
| `conversation.py`, `storage.py`, `search.py` | `Transcript.append` сворачивает старую копию одинакового вывода повторного чтения файла или таблицы после выполнения инструмента. Нового кэша нет. Единый `Transcript` с атомарной свёрткой ходов, общим с `Request` подсчётом размера, сворачиванием повторяющихся строк успешного `file_read` в `Transcript.append()` до следующего обращения к модели и сжатием крупного хода без разрыва пар вызов–ответ. Инкрементальный архив `Archive`, приватное хранилище + `load_settings`/`save_settings` (`settings.json` `0600`), `has_secret()` на границах записи/утечки, поиск FTS5 в памяти с LRU-кэшем. `invalidate_indexes(path)` закрывает все версии индекса затронутого файла после удаления или замены факта. Создание и выдача соединения синхронизированы с очисткой кэша |
| `observability.py` | JSONL-логирование `.logs/agent.jsonl` / `AGENT_LOG_PATH` (`0600`, ротация 1 МиБ × 3, `AGENT_LOG_LEVEL`, тихий `stderr` при уровне по умолчанию `info`, `exc_type` на ошибках) и терминальная очистка `safe()` |

### Границы ответственности

#### Хранилище и форматы

`Tables.table_aggregate` хранит числовой результат и счётчики качества в `_Aggregate`. Для `avg` без группировки выводит также использованную сумму. Группы сортируются по прежнему показателю. В журнал попадает число строк результата.

- `tables.py` читает дробные значения как текст. `checkpoint.py` сохраняет прежнее представление числа в квитанции, только если оно воспроизводит исходную запись без потерь.
- `tables._parse_write_payload` отклоняет невалидный JSON до обращения к `Workspace`, включая дубли ключей и нечисловые константы.
- `Tables.table_write` сверяет формат пути до разбора данных во всех режимах.
- `Workspace.write_text` вызывает `prepare_append` под блокировкой каталога. `tables._render_delimited` выравнивает строки по переданному снимку до атомарной публикации.
- `core` передаёт копию вызова с локальным описанием для CLI и чата. `Tasks.delete_item` сверяет снимок под блокировкой после ввода пользователя.
- `TaskItem.render_md` отделяет похожий на метаданные текст дополнительным пробелом. Существующий разборщик `tasks.md` читает обе формы.

#### Выполнение и восстановление

`core.run_task` проверяет завершение явных просьб сохранить Markdown или перечитать названную таблицу. Для проверки используются только факты текущего хода (`completed_ok_calls`, `mutated_ok_keys`, попытки записи и отказы). В пределах бюджета разрешена одна корректировка модели, без автоматического вызова инструмента. Повторное предложение записи после отказа запрещено. В `evals/report_eval.py` счётчики `prompts` разделены по фазам.

- `tools.canonical_call` сохраняет `content`, `data`, `old_text` и `new_text` без обрезки.
- `batch.mutation_target` различает операции, путь и содержимое в памяти хода. В сводку незавершённых изменений передаются только подпись и причина.
- `core` хранит ключи успешных чтений без самих результатов. Мутация сбрасывает ключи своей области (`files` включает таблицы), сохраняя ограничения других инструментов.
- `checkpoint.TurnCheckpoint` координирует подготовку, проверку ранее выполненных операций и запись в архив. `core` отвечает за порядок вызовов и разрешения, `batch` ведёт план.
- `CheckpointConflict` наследует `MemoryErrorLocal`. `core` обрабатывает его отдельно от сбоев профиля и не пишет текст исключения в журнал.
- `Request.fit_context` суммирует `ToolSpec.context_chars` по активному набору. Новый объект спецификации получает независимую оценку. Готовый JSON запроса и тексты диалога в кэш не попадают.
- `Budget.model` использует `llm.payload_size` для оценки байтов JSON. `_base_payload` собирает общие поля, `ToolSpec.function_definition` задаёт схему на отправку, `function_bytes` кэширует её размер. `_trim_history` на границах `group_turns` выбирает первый срез пропорционально превышению лимита, затем уточняет границу двоичным поиском. Исходная лента остаётся целой.
- `Transcript.compact_source` передаёт модели только полный материал. Пустой результат выбирает уже существующее локальное сжатие в чате.

`Session.begin_task` вызывает `Memory.refresh` до `Guard.begin_task`. Изменения в другом терминале видны со следующего хода.

`Tasks._select` фильтрует по статусу, сроку, тегу и приоритету до сериализации. Для `/agenda` и `task_list` границы дат определяет `_due_bucket`. Инструмент ограничивает размер вместе с оболочкой недоверенных данных.

#### Интерфейс и модель

`core.run_task` передаёт в `Session.record_request` запрос после ограничений символов и токенов. Для `/context` остаются только счётчики инструкций, схем, сообщений, результатов и доступных входных токенов. Cockpit независимо показывает лимиты запроса и истории, классический чат предлагает `/compact` при заполнении истории.

- После проверки записи `TaskEvents.on_image` передаёт относительный путь чату. `markdown.attach_images` добавляет недостающие ссылки только в интерактивном представлении. Тело PNG и дополнительные ссылки не попадают в историю модели.

- `core.run_task` ограничивает продление времени после подтверждения внешним сроком. Перед подготовкой контрольной точки проверяется оставшийся бюджет.

- Рабочий поток готовит `Preview` через `Workspace` и `chafa` с учётом точной ширины ленты. `Viewport` получает подпись и идентификатор снимка. Повторная отрисовка не читает файлов и не запускает процессы: при сужении ниже ширины кэша `chafa` временно возвращается карточка без разрыва строк. Во вложенных средах (`HC_TERMINAL_ID`, `HERDR_ENV`, `TMUX`, `STY`) и при `TERM=dumb` протокол Kitty отключён. Строки Kitty placeholders завершаются пробелом, чтобы не оставлять висячий диакритик. При сбросе очищаются кэш и размещения Smith.

- `WorkPlan` заменяет чеклист целиком только после валидации каждого шага. При ошибке прежний план сохраняется.

- `charts._parse_spec` проверяет числовой диапазон и поддерживаемые серии до построения осей. При отказе `markdown` сохраняет блок кода.

- `RequestCancellation` связывает текущий HTTP-сокет модели с одним фоновым потоком Cockpit. UI вызывает `shutdown`. Поток закрывает отменённое соединение, снимает регистрацию и завершает ход со статусом `cancelled`. Копии провайдера изолированы.

- В оформлении «Контур» функция `_answer_rows` резервирует ячейки рамки перед разметкой текста и изображений. `AfterInput` выводит подсказку без изменения буфера. `_hints` и `_status_bar` используют состояние ввода и снимок `Inspector`. Оформление не меняет данные для модели, истории и `/copy`.
- `Viewport` переиспользует строки неизменных сообщений при обновлении потока. Кэш ограничен текущей лентой, пересоздаётся при смене ширины или сворачивании и освобождается при очистке.

- `_ChatApp` выбирает Cockpit только при интерактивном вводе и выводе без `--classic`. Однократные вызовы и JSON обрабатывает CLI. Ввод и выбор в модальных окнах принадлежат `Application`. Фоновый поток передаёт снимки через `app.invalidate()`. На сбросе сессии очищается веб-разрешение.
- `ui.state` хранит только снимок телеметрии сессии и активного `WorkPlan` без фонового чтения дерева файлов и `tasks.md`. Для `/view ` используется ограниченный `Workspace._walk_entries` с проверкой путей и ссылок; префикс `@` свободен под будущих субагентов. Содержимое ленты и параметры подтверждений не журналируются.

- `core` завершает пакет с недоступным подтверждением записи до следующего ответа модели. Выполненные записи остаются в контрольной точке.
- `guard.approval_answer` разбирает явный ответ, `chat` и `cli` повторяют приглашение при неизвестном вводе.
- `cli.run_once` проверяет `ActionError` до обработки обычной строки, без обращения к провайдеру.
- `guard.build_system_prompt` получает имя из активного профиля для каждого запроса и версию из метаданных пакета с резервным чтением `pyproject.toml` в исходниках.
- `Web.answer` классифицирует ошибки ссылок. `core` даёт единственной повторной генерации причину и допустимые номера, исключая непроверенный черновик из истории.
- `llm.read_stream` сохраняет дробные фрагменты Workers AI через `_WorkersDecimal` до обработки `delta.content`. Остальные поля ответа проходят прежнюю проверку типов.
- `llm._decode_data` отличает `EmptyCompletion` от прочих `ProviderFailure`. Если предыдущий результат инструмента успешен, `core` может продолжить на `final_only`. В журнале остаются `invalid_response` с кодом `empty_content` и отдельное событие `empty_completion_retry`.
- `OpenAICompatibleProvider.complete` и `read_stream` отмечают этап ввода-вывода в `_ResponseInfo.stage` для кода таймаута. При повторном соединении отсчёт этапов начинается с отправки, общий дедлайн остаётся прежним.
- `llm._ResponseInfo` собирает метаданные JSON и SSE до декодирования решения. При HTTP 200 с ошибкой `invalid_response` и `model_finished` используют один код.

## Проверка и сопровождение

В `tests/test_guardrails.py` предел CPU-времени для проверки каждого из четырёх длинных входов `has_secret` составляет 250 мс.

- [Тесты Cockpit](tests/test_ui_cockpit.py) выполняются в `make check` с `create_pipe_input` и `DummyOutput`. Ручная проверка в TTY — `smith --demo` и `smith --demo --classic`.

- `make check` — автономные юнит-тесты (`unittest`), `ruff check`, `ruff format --check`, `mypy --strict` (включая `evals/`).
- `make eval` — 20 сквозных сценариев поведения ядра и политик.
- `python -m evals.live_eval --scenario report --model gemini --json` — [приёмка](docs/RELEASE_PLAN.md) на временном профиле. Проверяет отказ, запись, дело, восстановление, повторное чтение CSV и пересчёт. [Тесты с имитатором](tests/test_report_eval.py) входят в `make check`.
- `python -m evals.live_eval --scenario graphics --model gemini --json [--save-dir DIR]` — повторяемый бенчмарк графики ([evals/graphics_eval.py](evals/graphics_eval.py)): 3 синтетических PNG (`chart`, `card`, `compose`) с раздельной проверкой инструмента, единственного ряда и подписей, отдельного числа на карточке, заполнения холста фото и порядка наложения заголовка, размеров, `0600`, контраста WCAG, обрезки текста, лишних дат и числа попыток. [Тесты](tests/test_graphics_eval.py) входят в `make check`.
- `make context-benchmark` — [пять ходов](docs/ROADMAP.md#v22-контекст-и-измерения) в одной `Session` с единственным инструментом `file_read`. В [evals/context_eval.py](evals/context_eval.py) автономный провайдер извлекает коды из сообщений, которые ему передало ядро. В обоих режимах фиксируется наличие фактов до ответа модели и до возможного повторного чтения. При запуске через `--scenario context --model gemini` тот же сценарий выполняет реальная модель. Выбор модели через `make context-benchmark MODEL=gemini` сохраняет автономный режим.
- `python -m evals.tool_eval --model gemini35` — три синтетических запроса в одном диалоге SSE с единственным инструментом `calculate`. Замеряет время до и после инструмента, сопоставляет успешные вызовы, выражения и итоговый JSON по периодам.
- [Проверки внешних хуков и Herdr](docs/archive/2026-12-29-hooks/README.md) выполняются отдельно от приложения и CI. Проверка патча работает с временными копиями скриптов.
- `make local-check` — [диагностика Ollama](docs/PROVIDERS.md#как-проверить-доступ) и три синтетических задания с калькулятором на установленной локальной модели. Запускается отдельно от CI.
- `make retrieval-benchmark` — сравнение качества поиска FTS5 в памяти.
- `python -m evals.tool_eval --model gemini --scenario fx-pairs` — по три пары запросов о пересчёте валют с подсказкой и без неё. В `russian-pairs` для NVIDIA меняется режим рассуждения. Каждый вариант начинает отдельный сеанс. [Результаты и повтор одной пары](docs/PROVIDERS.md#парные-проверки-облачных-моделей).
- `make live-eval [MODEL=alibaba|nvidia]` — ручной прогон 7 синтетических сценариев с проверкой успешного вызова и аргументов через `TaskEvents` на реальной облачной модели (`evals/live_eval.py`).
- Документы: [AGENTS.md](AGENTS.md), [DESIGN.md](DESIGN.md), [docs/HOOKS.md](docs/HOOKS.md), [docs/PROVIDERS.md](docs/PROVIDERS.md), [docs/ROADMAP.md](docs/ROADMAP.md), [docs/TODO.md](docs/TODO.md), [docs/HANDOFF.md](docs/HANDOFF.md), [docs/adr/README.md](docs/adr/README.md).
