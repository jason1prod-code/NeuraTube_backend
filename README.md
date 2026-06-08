# NeuraTube — Backend

FastAPI backend для локальной админки NeuraTube: загрузка видео, обработка через FFmpeg, распознавание через Whisper/WhisperX, помощь LLM в поиске таймингов для shorts и ручное управление настройками монтажа.

## Идея проекта

NeuraTube — это локальный backend для создания shorts и работы с видео.

На текущем этапе LLM не является автономным агентом и не вызывает Python-функции сама.

LLM используется как помощник-монтажёр:

* анализирует текст, кадры и контекст видео;
* предлагает потенциально интересные моменты;
* предлагает start/end тайминги;
* помогает сформулировать hook, title, description;
* может объяснить, почему момент подходит для shorts.

Пользователь через админку сам управляет обработкой:

* выбирает видео;
* проверяет и корректирует тайминги;
* настраивает субтитры;
* выбирает цвет, размер, стиль анимации субтитров;
* выбирает формат видео;
* запускает обработку;
* смотрит результат;
* при необходимости пересобирает клип.

В будущем можно добавить режим, где LLM будет работать как полноценный монтажёр и строить сценарий обработки автоматически, но это не MVP.

---

## Основные разделы админки

Планируемые разделы:

```text
/admin
Главная страница админки.

/admin/videos
Загруженные исходные видео.

/admin/videos/wide
Страница широких видео: длинные горизонтальные видео, серии, выпуски, стримы.

/admin/clips
Страница клипов: найденные или нарезанные фрагменты.

/admin/shorts
Страница shorts-задач: подготовка вертикальных роликов.

/admin/editor
Страница, где LLM помогает как монтажёр: предлагает тайминги, хуки, названия и идеи.

/admin/settings
Настройки моделей, промптов, FFmpeg, субтитров и пресетов.

/admin/jobs
История задач обработки.

/admin/jobs/{job_id}
Детали конкретной задачи.
```

---

## Архитектурное правило

Backend не должен давать пользователю прямой доступ к базе.

Правильная схема:

```text
Пользователь
    ↓
HTML-админка / API backend
    ↓
backend
    ↓
PostgreSQL
```

PostgreSQL используется только backend-ом.

---

## Зависимости

* Python 3.12+
* FastAPI
* Uvicorn
* PostgreSQL database-проект
* psycopg
* pydantic-settings
* Jinja2
* python-multipart
* FFmpeg
* Whisper / WhisperX
* Ollama

---

## Структура

```text
backend/
├── venv/                              # Python-окружение backend-проекта, в git не кладём
│
├── app/
│   ├── __init__.py
│   ├── main.py                        # Точка входа FastAPI-приложения
│
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                  # Чтение .env и общих настроек проекта
│   │   └── paths.py                   # Абсолютные пути к storage, ffmpeg.exe, temp/output
│
│   ├── api/
│   │   ├── __init__.py
│   │   ├── router.py                  # Подключает JSON API endpoints
│   │   └── endpoints/
│   │       ├── __init__.py
│   │       ├── health.py              # Проверка состояния backend и подключения к БД
│   │       ├── videos.py              # API для загруженных видео
│   │       ├── clips.py               # API для клипов и найденных фрагментов
│   │       ├── shorts.py              # API для задач создания shorts
│   │       ├── editor.py              # API для LLM-помощника монтажёра
│   │       └── settings.py            # API для настроек моделей, промптов и пресетов
│
│   ├── admin/
│   │   ├── __init__.py
│   │   ├── router.py                  # HTML-админка
│   │   └── forms.py                   # Обработка HTML-форм админки
│
│   ├── db/
│   │   ├── __init__.py
│   │   ├── database.py                # Подключение к PostgreSQL через DATABASE_URL
│   │   └── repositories/
│   │       ├── __init__.py
│   │       ├── videos_repo.py         # Работа с исходными видео
│   │       ├── clips_repo.py          # Работа с клипами и таймингами
│   │       ├── jobs_repo.py           # Работа с задачами обработки
│   │       ├── settings_repo.py       # Настройки моделей, промптов, пресетов
│   │       ├── llm_repo.py            # LLM-модели и профили из БД
│   │       └── tools_repo.py          # Каталог backend-возможностей, не autonomous tool calling в MVP
│
│   ├── services/
│   │   ├── __init__.py
│   │
│   │   ├── ffmpeg/
│   │   │   ├── __init__.py
│   │   │   ├── extract_audio.py       # Извлечение аудио из видео через FFmpeg
│   │   │   ├── cutting.py             # Нарезка видео по start/end таймингам
│   │   │   ├── format.py              # Конвертация видео в вертикальный/широкий формат
│   │   │   ├── subtitles.py           # Рендер анимированных субтитров через FFmpeg
│   │   │   ├── concat.py              # Склейка фрагментов, hook и основного клипа
│   │   │   └── freeze_frame.py        # Стоп-кадр, intro hook, freeze-frame блоки
│   │
│   │   ├── whisper/
│   │   │   ├── __init__.py
│   │   │   ├── transcribe.py          # Распознавание аудио в текст
│   │   │   └── align.py               # Выравнивание слов и таймингов через WhisperX
│   │
│   │   ├── llm/
│   │   │   ├── __init__.py
│   │   │   ├── ollama.py              # Низкоуровневый клиент для Ollama
│   │   │   ├── prompts.py             # Промпты для поиска моментов и подсказок монтажёра
│   │   │   └── editor.py              # LLM-логика: предложить тайминги, hook, title, description
│   │
│   │   ├── vision/
│   │   │   ├── __init__.py
│   │   │   ├── frames.py              # Извлечение кадров из видео
│   │   │   └── analyze.py             # Анализ кадров через VLM
│   │
│   │   ├── tts/
│   │   │   ├── __init__.py
│   │   │   └── hook_audio.py          # Генерация озвучки для hook-интро
│   │
│   │   └── pipelines/
│   │       ├── __init__.py
│   │       ├── shorts_pipeline.py     # Сборка shorts по настройкам пользователя
│   │       ├── clip_pipeline.py       # Нарезка обычных клипов
│   │       └── wide_video_pipeline.py # Обработка широких видео, если понадобится
│
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── videos.py                  # Pydantic-схемы для видео
│   │   ├── clips.py                   # Pydantic-схемы для клипов и таймингов
│   │   ├── jobs.py                    # Pydantic-схемы для задач обработки
│   │   ├── settings.py                # Pydantic-схемы для настроек
│   │   ├── subtitles.py               # Pydantic-схемы для настроек субтитров
│   │   └── llm.py                     # Pydantic-схемы для LLM-ответов и предложений
│
│   ├── templates/
│   │   ├── base.html                  # Общий HTML-шаблон админки
│   │   ├── admin_index.html           # Главная страница админки
│   │   ├── videos.html                # Список исходных видео
│   │   ├── videos_wide.html           # Страница широких видео
│   │   ├── upload.html                # Загрузка видео
│   │   ├── clips.html                 # Список клипов
│   │   ├── clip_detail.html           # Детальная настройка клипа
│   │   ├── shorts.html                # Страница shorts-задач
│   │   ├── editor.html                # Страница LLM-монтажёра
│   │   ├── settings.html              # Модели, промпты, пресеты, параметры субтитров
│   │   ├── jobs.html                  # История задач
│   │   └── job_detail.html            # Детали одной задачи
│
│   └── static/
│       └── style.css                  # Стили HTML-админки
│
├── bin/
│   └── ffmpeg/
│       ├── ffmpeg.exe                 # Локальный FFmpeg для Windows
│       ├── ffprobe.exe                # Локальный ffprobe для анализа медиафайлов
│       └── README.md                  # Инструкция, куда положить ffmpeg.exe/ffprobe.exe
│
├── storage/
│   ├── uploads/                       # Загруженные пользователем видео
│   ├── output/                        # Готовые shorts, клипы, финальные видео
│   └── temp/                          # Временные файлы: wav/json/ass/frames
│
├── .env                               # Локальные настройки backend
├── .env.example                       # Пример env-настроек
├── .gitignore                         # Исключения git
├── requirements.txt                   # Python-зависимости backend
└── README.md                          # Документация backend
```

---

## Что сейчас НЕ делаем

В MVP не делаем autonomous agent, который сам ищет tools и вызывает функции.

То есть пока не делаем такую схему:

```text
LLM сама выбирает функцию
LLM сама строит цепочку tools
LLM сама вызывает executor
```

Сейчас делаем так:

```text
Пользователь загружает видео
    ↓
Whisper получает текст и тайминги
    ↓
LLM предлагает интересные моменты и тайминги
    ↓
Пользователь проверяет и редактирует
    ↓
Пользователь задаёт настройки субтитров/формата/hook
    ↓
Backend запускает pipeline
    ↓
FFmpeg/Whisper/TTS/Vision выполняют обработку
```

---

## Будущее расширение

Позже можно добавить режимы:

```text
1. Wide videos
Работа с длинными горизонтальными видео: серии, подкасты, интервью, стримы.

2. Clips
Работа с найденными или вручную созданными клипами.

3. Shorts
Подготовка вертикальных shorts/reels/tiktok.

4. LLM Editor
LLM помогает как монтажёр: предлагает тайминги, hook, title, description, объясняет потенциал момента.

5. Auto Agent
Будущий режим, где LLM сможет сама строить план обработки через registry/tools/executor.
```

`Auto Agent` пока не является частью MVP.

---

## PostgreSQL

Backend подключается к отдельному database-проекту через `DATABASE_URL`.

Локально:

```env
DATABASE_URL=postgresql://neuratube_user:neuratube_password@127.0.0.1:55432/neuratube
```

PostgreSQL напрямую не открываем для пользователя. К базе ходит только backend.

---

## `.env.example`

```env
APP_NAME=NeuraTube Backend
APP_ENV=local

DATABASE_URL=postgresql://neuratube_user:neuratube_password@127.0.0.1:55432/neuratube

API_PREFIX=/api

UPLOADS_DIR=storage/uploads
OUTPUT_DIR=storage/output
TEMP_DIR=storage/temp

FFMPEG_BIN_PATH=bin/ffmpeg/ffmpeg.exe
FFPROBE_BIN_PATH=bin/ffmpeg/ffprobe.exe

OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_LLM_MODEL=qwen3.5:9b
DEFAULT_VISION_MODEL=qwen2.5vl:3b
DEFAULT_EMBEDDING_MODEL=nomic-embed-text-v2-moe:latest

ADMIN_USERNAME=admin
ADMIN_PASSWORD=admin
```

---

## `requirements.txt`

```txt
fastapi
uvicorn[standard]
python-multipart
jinja2
pydantic
pydantic-settings
psycopg[binary,pool]
python-dotenv
requests
```

---

## Первый запуск

Из папки `backend/`:

```bat
python -m venv venv
venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Перед запуском backend должен быть поднят database-проект:

```bat
cd C:\Users\Stepan\Desktop\NeuraTube\database
docker compose up -d
python scripts\check_db.py
```

---

## Проверка backend

После запуска:

```text
http://127.0.0.1:8000/api/health
```

Админка:

```text
http://127.0.0.1:8000/admin
```

Если нужно открыть админку с другого устройства в той же Wi-Fi сети, backend запускается на:

```bat
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

И открывается по IP компьютера:

```text
http://IP_КОМПЬЮТЕРА:8000/admin
```

PostgreSQL при этом остаётся внутренним сервисом для backend.
