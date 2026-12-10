import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

IS_FROZEN = getattr(sys, "frozen", False)
if IS_FROZEN:
    BASE_DIR = Path(sys.executable).resolve().parent
    INTERNAL_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR))
else:
    BASE_DIR = Path(__file__).resolve().parent
    INTERNAL_DIR = BASE_DIR

DATA_DIR = BASE_DIR / "data"
PROFILES_DIR = DATA_DIR / "profiles"
DATASETS_DIR = DATA_DIR / "datasets"
OUTPUTS_DIR = DATA_DIR / "outputs"
MODELS_DIR = DATA_DIR / "models"
TEMP_DIR = DATA_DIR / "temp"
MOD_PROJECTS_DIR = DATA_DIR / "mod_projects"
LOGS_DIR = DATA_DIR / "logs"
DB_PATH = DATA_DIR / "voiceclone.db"

HF_CACHE_DIR = MODELS_DIR / ".hf_cache"
TORCH_CACHE_DIR = MODELS_DIR / ".torch_cache"
TTS_CACHE_DIR = MODELS_DIR / "coqui_xtts"

for directory in (
    DATA_DIR,
    PROFILES_DIR,
    DATASETS_DIR,
    OUTPUTS_DIR,
    MODELS_DIR,
    TEMP_DIR,
    MOD_PROJECTS_DIR,
    LOGS_DIR,
    HF_CACHE_DIR,
    TORCH_CACHE_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["HF_MODULES_CACHE"] = str(HF_CACHE_DIR / "modules")
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
os.environ["TTS_HOME"] = str(TTS_CACHE_DIR)


def cleanup_temp_dir() -> None:
    if not TEMP_DIR.exists():
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        return
    for item in TEMP_DIR.iterdir():
        try:
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        except Exception:
            pass


APP_VERSION = "2.2"
PROFILE_FORMAT_VERSION = "2.2"

DEFAULT_SAMPLE_RATE = 24000
MAX_REF_DURATION_SEC = 45.0
CHUNK_MAX_CHARS = 185
CHUNK_MIN_CHARS = 28
CROSSFADE_MS = 90
SENTENCE_PAUSE_MS = 320
PARAGRAPH_PAUSE_MS = 750
TARGET_RMS = 0.12
DEFAULT_CFG_STRENGTH = 2.0

# Hugging Face model revisions are immutable commit references, not moving `main` branches.
# Update these pins only after reviewing the upstream model files and license.
F5_RU_REPO_ID = "Misha24-10/F5-TTS_RUSSIAN"
F5_RU_REVISION = "433e98cd95f897c6e969688653e014dd0a81e1fb"
F5_RU_CKPT_FILENAME = "F5TTS_v1_Base_v2/model_last_inference.safetensors"
F5_RU_VOCAB_FILENAME = "F5TTS_v1_Base/vocab.txt"

VOCOS_REPO_ID = "charactr/vocos-mel-24khz"
VOCOS_REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"

ACCENTIK_REPO_ID = "TeraSpace/accentik"
ACCENTIK_REVISION = "daad4bfd2bdc795fcf4d0dd5346c009036af56b9"

# Faster-Whisper model repositories are pinned to full immutable commit SHAs.
WHISPER_MODEL_REVISIONS: Dict[str, str] = {
    "tiny": "d90ca5fe260221311c53c58e660288d3deb8d356",
    "small": "536b0662742c02347bc0e980a01041f333bce120",
    "medium": "08e178d48790749d25932bbc082711ddcfdfbc4f",
    "large-v3-turbo": "8283ed00b2421d2fd0a01a0f844e3531aebb1e25",
}

# Silero distributes this .pt file from a direct URL. No publisher-provided
# SHA-256 checksum was available to verify at the time these changes were made.
# Keep empty until an official digest is published and independently verified.
SILERO_MODEL_URL = "https://models.silero.ai/models/tts/ru/v5_ru.pt"
SILERO_MODEL_SHA256 = ""

ACCENT_MODEL_ENGINES: Dict[str, str] = {
    "accentik": "Accentik (TeraSpace/accentik — контекстная RuModernBERT + буква ё, ~140 МБ) [Рекомендуется]",
    "ruaccent": "RUAccent Turbo 3.1 (Словарь + ONNX-модель омографов, ~120 МБ)",
}

FINETUNE_DEFAULT_CONFIG: Dict[str, Any] = {
    "batch_size_per_gpu": 1200,
    "grad_accumulation_steps": 8,
    "learning_rate": 1e-5,
    "epochs": 12,
    "warmup_steps": 20,
    "mixed_precision": "fp16",
}

SYNTHESIS_PRESETS: Dict[str, Dict[str, Any]] = {
    "Аудиокнига (Размеренно)": {
        "speed": 0.95,
        "nfe_step": 32,
        "cfg_strength": 2.0,
        "sentence_pause_ms": 360,
        "paragraph_pause_ms": 800,
        "description": "Плавная, вдумчивая подача с комфортными паузами между абзацами для долгого прослушивания.",
    },
    "Игровая реплика (Чётко и плотно)": {
        "speed": 1.0,
        "nfe_step": 32,
        "cfg_strength": 2.2,
        "sentence_pause_ms": 220,
        "paragraph_pause_ms": 420,
        "description": "Плотная динамичная подача с усиленной привязкой к тембру эталона и короткими паузами.",
    },
    "Многоголосый диалог (Естественно)": {
        "speed": 1.0,
        "nfe_step": 32,
        "cfg_strength": 2.0,
        "sentence_pause_ms": 280,
        "paragraph_pause_ms": 550,
        "description": "Сбалансированный режим для живых диалогов между несколькими персонажами.",
    },
    "Быстрый черновик (NFE 16)": {
        "speed": 1.0,
        "nfe_step": 16,
        "cfg_strength": 2.0,
        "sentence_pause_ms": 300,
        "paragraph_pause_ms": 650,
        "description": "Ускоренная в 2 раза генерация для быстрой проверки текста и ударений.",
    },
}

DEFAULT_EMOTION_CATEGORIES = [
    "По умолчанию (Neutral)",
    "Бой / Крик (Combat)",
    "Шёпот (Whisper)",
    "Злость (Angry)",
    "Радость (Happy)",
    "Ранение / Боль (Pain)",
    "Грусть (Sad)",
]

VOCAL_ISOLATION_LABEL = "Очистить голос от фоновой музыки и шумов игры (AI Isolation — доп. опция)"
VOCAL_ISOLATION_TOOLTIP = (
    "Дополнительная функция глубокой очистки аудио (по умолчанию отключена для экономии ресурсов ПК).\n"
    "Включите эту опцию, если вы используете записи, вырезанные напрямую из геймплея, катсцен или стримов,\n"
    "где на фоне голоса слышна музыка, ветер, выстрелы или гул окружения.\n"
    "Нейросеть отделит чистый голос актёра от посторонних звуков перед клонированием или обучением.\n"
    "Внимание: на время очистки потребуется дополнительно ~1.5 ГБ памяти и около 3–5 секунд на каждый файл."
)

EQ_MATCHING_LABEL = "Подогнать тембр и акустику (АЧХ) под оригинальный файл игры (EQ Match — доп. опция)"
EQ_MATCHING_TOOLTIP = (
    "Дополнительная функция спектрального сопоставления (по умолчанию отключена).\n"
    "Анализирует частотный баланс (эквалайзер) оригинальной игровой реплики и переносит его на сгенерированную русскую озвучку.\n"
    "Позволяет убрать ощущение «слишком сухой студийной записи» и органично вписать новый голос в звуковую среду игры."
)

EXPORT_SAMPLE_RATES = [22050, 24000, 44100, 48000]
EXPORT_FORMATS = ["wav", "ogg", "flac", "mp3"]
EXPORT_CHANNELS = {
    "Моно (1 канал — стандарт для 3D-позиционирования в играх)": 1,
    "Стерео (2 канала — для катсцен и аудиокниг)": 2,
}

WHISPER_MODEL_SIZES = {
    "tiny": "tiny (~75 МБ — сверхбыстрая, базовая точность)",
    "small": "small (~460 МБ — оптимальный баланс скорости и точности)",
    "medium": "medium (~1.5 ГБ — высокая точность для сложных текстов)",
    "large-v3-turbo": "large-v3-turbo (~1.6 ГБ — максимальная студийная точность)",
}