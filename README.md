<div align="center">

# VoiceClone Studio 2.2

**Локальная студия клонирования голоса, озвучивания книг и дубляжа игр**

[![Python](https://img.shields.io/badge/Python-3.11_(Auto_via_uv)-3776AB?style=flat-square&logo=python&logoColor=white)](#быстрый-старт)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.4_%7C_CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#системные-требования)
[![Platform](https://img.shields.io/badge/OS-Windows_%7C_Linux-0078D6?style=flat-square)](#быстрый-старт)
[![Local Only](https://img.shields.io/badge/Privacy-100%25_Local-2EA043?style=flat-square)](#возможности)

[Быстрый старт](#быстрый-старт) • [Возможности](#возможности) • [Требования](#системные-требования) • [FAQ](#частые-вопросы) • [Лицензии](#лицензии-и-ответственность)

<br>
<img src="assets/screenshot.png" alt="VoiceClone Studio UI" width="850">


</div>

---

Все вычисления выполняются локально на вашем ПК — без облачных API, подписок и лимитов. Веса нейросетей и кэш изолированы внутри папки проекта (`data/models/`) и не засоряют системный диск.

## Быстрый старт

### Windows (в 1 клик)

1. Скачайте репозиторий через **Code → Download ZIP** (или `git clone https://github.com/EXI-stack/VoiceClone-Studio.git`) и распакуйте в любую папку.
2. Запустите **`start.bat`**.
3. При первом открытии студии в окне **Pre-flight Check** нажмите **«Установить базовые модели (2 ГБ)»**.

> [!NOTE]
> **Ставить Python вручную не нужно.** Скрипт `start.bat` через менеджер `uv` сам скачает изолированный Python 3.11 внутрь `.venv`, определит наличие видеокарты NVIDIA (поставит PyTorch с CUDA 12.4 или CPU-версию) и не затронет ваш системный Python. Для работы на GPU нужен только актуальный драйвер NVIDIA (проверяется командой `nvidia-smi`).

<details>
<summary><b>Ручная установка / Linux</b></summary>

Требуется **Python 3.10 или 3.11** (на 3.13+ часть аудио- и CUDA-пакетов может быть недоступна).

```bash
git clone [https://github.com/EXI-stack/VoiceClone-Studio.git](https://github.com/EXI-stack/VoiceClone-Studio.git)
cd VoiceClone-Studio

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Для NVIDIA GPU (CUDA 12.4):
pip install torch torchaudio torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
# Либо только для CPU:
# pip install torch torchaudio torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

pip install -r requirements.txt
python main.py
```

</details>

---

## Системные требования

| Компонент | Минимум (CPU / Silero) | Рекомендуется (F5-TTS / Обучение) |
| :--- | :--- | :--- |
| **ОС** | Windows 10/11 (64-bit), Linux | Windows 10/11 (64-bit) |
| **Видеокарта** | Без GPU (только Silero TTS v5) | **NVIDIA RTX 6–8+ ГБ VRAM** (CUDA 12.x) |
| **ОЗУ** | 8 ГБ | 16–32 ГБ |
| **Диск** | 4 ГБ (базовый пакет моделей) | 10–15 ГБ (датасеты и Fine-Tuning) |

---

## Возможности

### Клонирование голоса и эталоны
* **Zero-Shot за 6–12 секунд:** запись через встроенную студию или импорт `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`.
* **Оценка качества записи:** автоматический расчёт SNR (дБ), клиппинга и чистой речи с рекомендациями.
* **Эмоции и очистка:** отдельные референсы под эмоции (`Neutral`, `Combat`, `Whisper`, `Angry` и др.), опциональная очистка голоса от игровой музыки через **Hybrid Demucs**.
* **Портативные профили `.vprofile`:** экспорт и перенос голоса, эмоций, словаря и дообученных весов одним архивом.

### Студия озвучки текста и книг
* **Длинные тексты (10 000+ слов):** нормализация чисел и дат, защита сокращений, бесшовная склейка чанков с кроссфейдами.
* **Smart Accent View:** двухрежимный редактор ударений (визуальный просмотр с подсветкой гласных и точная правка `+` по двойному клику / `Ctrl+E`).
* **Диалоги и дубли:** разметка `[Персонаж | Эмоция]: реплика` и пакетная генерация 1–5 дублей за проход.

### Дообучение (Fine-Tuning F5-TTS)
* **Автосборка датасета:** VAD-нарезка по паузам, группировка фраз по 4.5–9 сек, транскрибация через Faster-Whisper и автоударения.
* **Адаптация под 8 ГБ VRAM:** обучение в `BF16/FP16` с заморозкой текстового энкодера (`text_embed`) и EMA-весами (`model_finetuned.safetensors`).

### Русификация и дубляж игр
* **Импорт локализаций:** `.CSV`, `.TSV`, `.JSON` (есть готовый шаблон `sample_localization.csv`) или генерация таблицы прямо из папки аудиофайлов игры.
* **Дубляж и Закадр:** WSOLA Time-Stretch под тайминг оригинала, Auto-Ducking для закадра, спектральный **EQ Matching** под акустику сцены.
* **Кэш `synth_hash`:** пропуск уже озвученных реплик при повторном запуске.

### Память и локальный API
* **Контроль VRAM:** мониторинг загруженных моделей, выгрузка в 1 клик, выбор Whisper и акцентуатора (`Accentik` / `RUAccent`).
* **OpenAI-совместимый API:** встроенный FastAPI-сервер на `http://127.0.0.1:8010` (`POST /v1/audio/speech`, `GET /v1/voices`) для подключения к LM Studio и внешним скриптам.

---

<details>
<summary><b>Что входит в базовый пакет моделей (~2 ГБ)</b></summary>

Скачивается автоматически при первом запуске в `data/models/`:

| Модель | Размер | Назначение |
| :--- | :--- | :--- |
| **F5-TTS Russian Base + Vocos** | ~1350 МБ | Основной движок клонирования голоса |
| **Faster-Whisper (small)** | ~460 МБ | Распознавание эталонов и транскрибация датасетов |
| **Accentik (`TeraSpace/accentik`)** | ~140 МБ | Контекстные русские ударения и восстановление `ё` |
| **Silero TTS v5 RU** | ~95 МБ | Быстрый синтез речи (работает даже на CPU) |

Дополнительные модели (**RUAccent Turbo 3.1**, **Hybrid Demucs**, **Whisper large-v3-turbo**) можно докачать в разделе **«Модели и память»**.

</details>

<details>
<summary><b>Структура проекта</b></summary>

```text
VoiceClone_Studio/
├── start.bat                # Автоустановщик (uv + Python 3.11) и лаунчер
├── main.py                  # Точка входа
├── config.py                # Пути, изоляция кэшей data/models, пресеты
├── database.py              # SQLite (профили, эмоции, очередь, моды, словарь)
├── api_server.py            # Локальный FastAPI-сервер (OpenAI TTS API)
├── requirements.txt         # Зависимости Python (без PyTorch)
├── core/                    # Аудио, текст, ASR, TTS, Fine-Tuning, моды
├── workers/                 # Фоновые потоки QThread
└── ui/                      # Интерфейс PySide6 (Midnight Console)
```

</details>

---

## Частые вопросы

<details>
<summary><b>Ошибка <code>CUDA Out of Memory</code> (не хватает видеопамяти)</b></summary>

* Нажмите **«Очистить VRAM»** в верхней панели.
* В разделе «Модели и память» переключите Faster-Whisper на `tiny` или `small`.
* В тонких настройках снизьте `NFE` с `32` до `16`.

</details>

<details>
<summary><b>Как подключить опциональный движок Coqui XTTS-v2?</b></summary>

`coqui-tts` намеренно вынесен за пределы `requirements.txt` из-за частых конфликтов версий с `transformers`. При необходимости установите его в созданное окружение отдельно:

```powershell
uv pip install --python .venv\Scripts\python.exe coqui-tts
```

</details>

<details>
<summary><b>Не сохраняются файлы в <code>.mp3</code> или <code>.ogg</code></b></summary>

Базовый `imageio-ffmpeg` ставится автоматически, но при системных конфликтах установите обычный `ffmpeg` и добавьте его в `PATH`. Экспорт в `.wav` работает без внешних зависимостей.

</details>

---

## Лицензии и ответственность

Код оболочки распространяется как открытое ПО. Загружаемые веса нейросетей подчиняются лицензиям их авторов:

| Компонент | Лицензия |
| :--- | :--- |
| **F5-TTS Russian (`Misha24-10/F5-TTS_RUSSIAN`)** | CC-BY-NC 4.0 *(некоммерческое использование)* |
| **Vocos, Silero v5, Faster-Whisper, Accentik, RUAccent, Demucs** | MIT |
| **Coqui XTTS-v2** *(опционально)* | CPML 1.0 *(некоммерческое использование)* |

> [!IMPORTANT]
> Инструмент предназначен для личных проектов, моддинга игр, аудиокниг и исследований. Перед клонированием голоса реального человека убедитесь, что у вас есть его согласие или законное право на использование записи.
