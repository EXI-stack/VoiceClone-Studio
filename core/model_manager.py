import gc
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import torch

from config import (
    ACCENTIK_REPO_ID,
    ACCENTIK_REVISION,
    DATASETS_DIR,
    F5_RU_CKPT_FILENAME,
    F5_RU_REPO_ID,
    F5_RU_REVISION,
    F5_RU_VOCAB_FILENAME,
    MODELS_DIR,
    SILERO_MODEL_SHA256,
    SILERO_MODEL_URL,
    VOCOS_REPO_ID,
    VOCOS_REVISION,
    WHISPER_MODEL_SIZES,
)
from core.asr_engine import ASREngine
from core.text_processor import RussianAccentizer
from core.model_integrity import (
    download_pinned_snapshot, revision_matches, verify_sha256, write_sha256_sidecar,
)

_INCOMPLETE_SUFFIXES = (".incomplete", ".part", ".lock", ".tmp")

MIN_RECOMMENDED_DISK_FREE_GB = 8.0
MIN_BASE_PACK_DISK_FREE_GB = 2.5

MODEL_LICENSES: Dict[str, Dict[str, Any]] = {
    "f5_tts_ru": {
        "model_title": "F5-TTS Russian Base (+ Vocos)",
        "license_type": "CC-BY-NC 4.0 (Non-Commercial)",
        "short_badge": "CC-BY-NC",
        "is_non_commercial": True,
        "commercial_status": "Только некоммерческое использование",
        "source": "Misha24-10/F5-TTS_RUSSIAN (на базе SWivid/F5-TTS) + charactr/vocos-mel-24khz (MIT)",
        "summary": (
            "Веса модели F5-TTS распространяются по лицензии Creative Commons Attribution-NonCommercial 4.0 "
            "(CC-BY-NC-4.0), унаследованной от обучающего датасета Emilia. Вокодер Vocos распространяется по лицензии MIT."
        ),
        "warning": (
            "Коммерческое использование весов F5-TTS (платные сервисы, продажа озвучки, коммерческие релизы) "
            "запрещено условиями лицензии CC-BY-NC 4.0 без отдельного разрешения правообладателей."
        ),
    },
    "xtts_v2": {
        "model_title": "Coqui XTTS-v2",
        "license_type": "CPML 1.0 (Coqui Public Model License — Non-Commercial)",
        "short_badge": "CPML Non-Commercial",
        "is_non_commercial": True,
        "commercial_status": "Только некоммерческое использование",
        "source": "coqui/XTTS-v2",
        "summary": (
            "Веса Coqui XTTS-v2 распространяются под лицензией Coqui Public Model License 1.0.0 (CPML), "
            "предназначенной исключительно для некоммерческих, исследовательских и личных проектов."
        ),
        "warning": (
            "Коммерческое использование весов XTTS-v2 запрещено лицензией CPML без приобретения "
            "коммерческой лицензии у правообладателя."
        ),
    },
    "silero_ru": {
        "model_title": "Silero TTS v5 RU",
        "license_type": "MIT",
        "short_badge": "MIT",
        "is_non_commercial": False,
        "commercial_status": "Разрешено личное и коммерческое использование",
        "source": "snakers4/silero-models (models.silero.ai)",
        "summary": (
            "Модель Silero TTS v5 RU распространяется под открытой лицензией MIT. "
            "Разрешено личное, открытое и коммерческое использование при сохранении уведомления об авторстве."
        ),
        "warning": "",
    },
    "accentik": {
        "model_title": "Accentik (TeraSpace/accentik)",
        "license_type": "accentik-openrail-m-public-attribution (custom) + LICENSE-OPENRAIL",
        "short_badge": "Custom attribution",
        "is_non_commercial": False,
        "commercial_status": "Личное и коммерческое использование разрешено при соблюдении LICENSE / LICENSE-OPENRAIL; публичным проектам нужна атрибуция",
        "source": "TeraSpace/accentik (Hugging Face model card and license)",
        "summary": (
            "Accentik использует собственную лицензию accentik-openrail-m-public-attribution совместно с LICENSE-OPENRAIL. "
            "Карточка модели разрешает бесплатное личное и коммерческое использование при соблюдении условий; "
            "публичный проект должен разместить видимую атрибуцию TeraSpace со ссылкой на модель. Это не MIT."
        ),
        "warning": (
            "Перед распространением или коммерческим использованием прочитайте оба файла лицензии upstream: LICENSE и LICENSE-OPENRAIL. "
            "Публичный проект обязан включить видимую атрибуцию: Russian word stress powered by Accentik by TeraSpace."
        ),
    },
    "ruaccent": {
        "model_title": "RUAccent Turbo 3.1",
        "license_type": "MIT",
        "short_badge": "MIT",
        "is_non_commercial": False,
        "commercial_status": "Разрешено личное и коммерческое использование",
        "source": "RUAccent (HuggingFace / ONNX)",
        "summary": (
            "Словарь и нейросеть омографов RUAccent распространяются под открытой лицензией MIT. "
            "Допускается личное и коммерческое использование."
        ),
        "warning": "",
    },
    "vocal_separator": {
        "model_title": "Hybrid Demucs AI Isolation",
        "license_type": "MIT for code; model-weight terms must be checked separately",
        "short_badge": "Check weights",
        "is_non_commercial": False,
        "commercial_status": "Не делать вывод о коммерческих правах на веса без проверки их источника",
        "source": "torchaudio HDEMUCS_HIGH_MUSDB_PLUS / Demucs",
        "summary": (
            "Лицензия MIT на исходный код Demucs сама по себе не подтверждает лицензию обучающих весов "
            "и права на обучающие данные. Условия конкретных весов нужно проверять отдельно."
        ),
        "warning": (
            "В этом каталоге нельзя считать коммерческое использование весов Hybrid Demucs автоматически разрешённым. "
            "Проверьте условия upstream-модели и датасета перед распространением результата."
        ),
    },
    "faster_whisper": {
        "model_title": "Faster-Whisper (CTranslate2)",
        "license_type": "MIT",
        "short_badge": "MIT",
        "is_non_commercial": False,
        "commercial_status": "Разрешено личное и коммерческое использование",
        "source": "Systran / deepdml (конвертация OpenAI Whisper)",
        "summary": (
            "Модели tiny/small/medium в репозиториях Systran помечены MIT. "
            "large-v3-turbo в репозитории deepdml помечена Apache-2.0; исходный OpenAI Whisper также имеет отдельные условия."
        ),
        "warning": "",
    },
}

BASE_MODELS_PACK: List[Dict[str, Any]] = [
    {
        "key": "f5_tts_ru",
        "whisper_size": "",
        "name": "F5-TTS Russian Base (+ Vocos)",
        "role": "Основное клонирование голоса",
        "size_mb": 1350,
    },
    {
        "key": "faster_whisper:small",
        "whisper_size": "small",
        "name": "Faster-Whisper [small]",
        "role": "Распознавание эталонов и датасетов",
        "size_mb": 460,
    },
    {
        "key": "accentik",
        "whisper_size": "",
        "name": "Accentik (TeraSpace/accentik)",
        "role": "Контекстные ударения и буква «ё»",
        "size_mb": 140,
    },
    {
        "key": "silero_ru",
        "whisper_size": "",
        "name": "Silero TTS v5 RU",
        "role": "Сверхбыстрый русский TTS",
        "size_mb": 95,
    },
]


class ModelAndVRAMManager:

    @staticmethod
    def get_model_license_info(model_key: str) -> Dict[str, Any]:
        raw_key = (model_key or "").strip().lower()
        if raw_key.startswith("faster_whisper"):
            if "large-v3-turbo" in raw_key:
                result = dict(MODEL_LICENSES["faster_whisper"])
                result.update({
                    "model_title": "Faster-Whisper large-v3-turbo (deepdml)",
                    "license_type": "Apache-2.0",
                    "short_badge": "Apache-2.0",
                    "source": "deepdml/whisper-large-v3-turbo (Hugging Face)",
                    "summary": "Репозиторий deepdml/whisper-large-v3-turbo помечен Apache-2.0.",
                    "warning": "Проверьте также условия базовой модели Whisper и применимые требования к атрибуции.",
                })
                result["key"] = model_key
                return result
            norm_key = "faster_whisper"
        elif "xtts" in raw_key:
            norm_key = "xtts_v2"
        elif "f5" in raw_key:
            norm_key = "f5_tts_ru"
        elif "silero" in raw_key:
            norm_key = "silero_ru"
        elif "accentik" in raw_key:
            norm_key = "accentik"
        elif "ruaccent" in raw_key:
            norm_key = "ruaccent"
        elif "demucs" in raw_key or "vocal" in raw_key:
            norm_key = "vocal_separator"
        else:
            norm_key = raw_key

        info = MODEL_LICENSES.get(norm_key)
        if info is not None:
            result = dict(info)
            result["key"] = model_key
            return result

        return {
            "key": model_key,
            "model_title": model_key or "Неизвестная модель",
            "license_type": "Проверьте лицензию репозитория",
            "short_badge": "Custom",
            "is_non_commercial": False,
            "commercial_status": "Уточните условия в репозитории модели",
            "source": "Внешний репозиторий модели",
            "summary": (
                "Точный тип лицензии для этой модели не задан в каталоге. "
                "Перед коммерческим использованием проверьте файл LICENSE в исходном репозитории."
            ),
            "warning": "",
        }

    @staticmethod
    def get_disk_space_report(min_free_gb: float = MIN_RECOMMENDED_DISK_FREE_GB) -> Dict[str, Any]:
        """Проверяет свободное место на дисках C:/D: (Windows) и на диске с data/models."""
        target_path = MODELS_DIR.resolve()
        drives: List[Dict[str, Any]] = []
        seen_ids = set()

        def _inspect_path(label: str, path_str: str, is_app_drive: bool = False) -> Dict[str, Any]:
            try:
                usage = shutil.disk_usage(path_str)
                total_gb = round(usage.total / (1024 ** 3), 1)
                free_gb = round(usage.free / (1024 ** 3), 1)
                used_gb = round(usage.used / (1024 ** 3), 1)
                used_pct = int(min(100, round((usage.used / max(1, usage.total)) * 100)))
                return {
                    "label": label,
                    "path": path_str,
                    "exists": True,
                    "is_app_drive": is_app_drive,
                    "free_gb": free_gb,
                    "total_gb": total_gb,
                    "used_gb": used_gb,
                    "used_percent": used_pct,
                    "meets_min": free_gb >= min_free_gb,
                }
            except Exception:
                return {
                    "label": label,
                    "path": path_str,
                    "exists": False,
                    "is_app_drive": is_app_drive,
                    "free_gb": 0.0,
                    "total_gb": 0.0,
                    "used_gb": 0.0,
                    "used_percent": 0,
                    "meets_min": False,
                }

        if os.name == "nt":
            app_drive = os.path.splitdrive(str(target_path))[0].upper()
            candidates: List[tuple[str, str]] = [("C:", "C:\\"), ("D:", "D:\\")]
            if app_drive and app_drive not in ("C:", "D:"):
                candidates.append((app_drive, f"{app_drive}\\"))

            for drv_label, drv_root in candidates:
                if drv_label in seen_ids:
                    continue
                seen_ids.add(drv_label)
                is_app = (drv_label == app_drive)
                if os.path.exists(drv_root):
                    drives.append(_inspect_path(drv_label, drv_root, is_app_drive=is_app))
                else:
                    drives.append(
                        {
                            "label": drv_label,
                            "path": drv_root,
                            "exists": False,
                            "is_app_drive": is_app,
                            "free_gb": 0.0,
                            "total_gb": 0.0,
                            "used_gb": 0.0,
                            "used_percent": 0,
                            "meets_min": False,
                        }
                    )
        else:
            drives.append(_inspect_path(str(target_path.anchor or "/"), str(target_path), is_app_drive=True))

        app_entry = next((d for d in drives if d.get("is_app_drive") and d.get("exists")), None)
        if app_entry is None:
            app_entry = _inspect_path(str(target_path), str(target_path), is_app_drive=True)
            if app_entry["exists"]:
                drives.append(app_entry)

        app_free_gb = float(app_entry.get("free_gb", 0.0)) if app_entry else 0.0
        app_label = str(app_entry.get("label", str(target_path))) if app_entry else str(target_path)

        if app_free_gb >= min_free_gb:
            status = "ok"
            summary = f"Диск {app_label} (модели): свободно {app_free_gb:.1f} ГБ (норма ≥ {min_free_gb:.0f} ГБ)"
        elif app_free_gb >= MIN_BASE_PACK_DISK_FREE_GB:
            status = "warn"
            summary = (
                f"Диск {app_label} (модели): свободно {app_free_gb:.1f} ГБ — меньше рекомендуемых "
                f"{min_free_gb:.0f} ГБ (хватит на базовый пакет, но мало для кэша и Fine-Tuning)"
            )
        else:
            status = "fail"
            summary = (
                f"Недостаточно места на диске {app_label}: свободно {app_free_gb:.1f} ГБ "
                f"(требуется минимум {min_free_gb:.0f} ГБ)"
            )

        return {
            "status": status,
            "min_free_gb": min_free_gb,
            "app_drive_label": app_label,
            "app_free_gb": app_free_gb,
            "models_dir": str(target_path),
            "drives": drives,
            "summary": summary,
        }

    @classmethod
    def get_base_models_status(
        cls,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ) -> Dict[str, Any]:
        catalog = cls.get_models_catalog_status(
            active_whisper_size="small",
            active_accent_model="accentik",
            synthesizer=synthesizer,
            asr_engine=asr_engine,
        )
        by_key = {item["key"]: item for item in catalog}

        items: List[Dict[str, Any]] = []
        total_mb = 0
        missing_mb = 0
        missing_items: List[Dict[str, Any]] = []

        for spec in BASE_MODELS_PACK:
            key = spec["key"]
            cat = by_key.get(key, {})
            lic = cls.get_model_license_info(key)
            is_dl = bool(cat.get("is_downloaded", False))
            size_mb = int(spec["size_mb"])
            total_mb += size_mb
            entry = {
                "key": key,
                "whisper_size": spec.get("whisper_size", ""),
                "name": spec["name"],
                "role": spec["role"],
                "size_mb": size_mb,
                "expected_size": f"~{size_mb} МБ",
                "disk_size_mb": float(cat.get("disk_size_mb", 0.0)),
                "is_downloaded": is_dl,
                "license_type": lic["license_type"],
                "license_badge": lic["short_badge"],
                "is_non_commercial": bool(lic["is_non_commercial"]),
            }
            items.append(entry)
            if not is_dl:
                missing_mb += size_mb
                missing_items.append(entry)

        return {
            "items": items,
            "missing_items": missing_items,
            "total_mb": total_mb,
            "missing_mb": missing_mb,
            "missing_count": len(missing_items),
            "all_downloaded": len(missing_items) == 0,
        }

    @classmethod
    def run_preflight_checks(
        cls,
        min_free_gb: float = MIN_RECOMMENDED_DISK_FREE_GB,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Собирает полную сводку для диалога первого запуска (GPU/CUDA, диск, базовые модели)."""
        vram = cls.get_vram_status()
        cuda_build = getattr(torch.version, "cuda", None)

        if vram["available"]:
            total_vram = float(vram.get("total_gb", 0.0))
            if total_vram >= 6.0:
                gpu_status = "ok"
                gpu_summary = (
                    f"Обнаружена NVIDIA GPU: {vram['device_name']} "
                    f"({total_vram:.1f} ГБ VRAM, CUDA {cuda_build or 'OK'})"
                )
                gpu_detail = "Ускорение на видеокарте готово для F5-TTS, Faster-Whisper и Fine-Tuning."
            else:
                gpu_status = "warn"
                gpu_summary = (
                    f"Обнаружена NVIDIA GPU: {vram['device_name']} "
                    f"({total_vram:.1f} ГБ VRAM, CUDA {cuda_build or 'OK'})"
                )
                gpu_detail = (
                    "Объём видеопамяти меньше 6 ГБ. Для стабильной работы используйте NFE 16 "
                    "и Whisper tiny/small, а также очищайте VRAM при смене задач."
                )
        else:
            gpu_status = "warn"
            gpu_summary = "Видеокарта NVIDIA / CUDA не обнаружена (режим CPU)"
            if not cuda_build:
                gpu_detail = (
                    "Установлена CPU-сборка PyTorch (без поддержки CUDA). "
                    "Синтез F5-TTS на CPU работает значительно медленнее; для быстрого старта доступен Silero TTS v5."
                )
            else:
                gpu_detail = (
                    f"PyTorch собран с CUDA {cuda_build}, но совместимый GPU или драйвер NVIDIA не найден. "
                    "Проверьте драйвер видеокарты или работайте в режиме CPU."
                )

        disk = cls.get_disk_space_report(min_free_gb=min_free_gb)
        base_pack = cls.get_base_models_status(synthesizer=synthesizer, asr_engine=asr_engine)

        return {
            "gpu": {
                "status": gpu_status,
                "available": bool(vram["available"]),
                "device_name": vram["device_name"],
                "total_gb": float(vram.get("total_gb", 0.0)),
                "cuda_version": cuda_build or "",
                "summary": gpu_summary,
                "detail": gpu_detail,
            },
            "disk": disk,
            "base_pack": base_pack,
        }

    @staticmethod
    def get_vram_status() -> Dict[str, Any]:
        if not torch.cuda.is_available():
            return {
                "available": False,
                "device_name": "CPU (CUDA не обнаружена)",
                "allocated_gb": 0.0,
                "reserved_gb": 0.0,
                "total_gb": 0.0,
                "percent": 0,
                "formatted": "○ Режим CPU (Видеокарта NVIDIA не используется)",
            }

        try:
            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / (1024 ** 3)
            alloc_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
            res_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)
            used_gb = max(alloc_gb, res_gb)
            pct = int(min(100, round((used_gb / max(0.1, total_gb)) * 100)))
            return {
                "available": True,
                "device_name": props.name,
                "allocated_gb": round(alloc_gb, 2),
                "reserved_gb": round(res_gb, 2),
                "total_gb": round(total_gb, 1),
                "percent": pct,
                "formatted": f"● {props.name} | VRAM: {used_gb:.2f} / {total_gb:.1f} ГБ ({pct}%)",
            }
        except Exception:
            return {
                "available": False,
                "device_name": "Ошибка чтения CUDA",
                "allocated_gb": 0.0,
                "reserved_gb": 0.0,
                "total_gb": 0.0,
                "percent": 0,
                "formatted": "○ Статус VRAM недоступен",
            }

    @staticmethod
    def _is_synthesizer_busy(synthesizer: Optional[Any]) -> bool:
        if synthesizer is None:
            return False
        lock = getattr(synthesizer, "_synth_lock", None)
        if lock is None:
            return False
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
            return False
        return True

    @classmethod
    def free_all_vram(
        cls,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
        vocal_separator: Optional[Any] = None,
    ) -> str:
        synth_busy = cls._is_synthesizer_busy(synthesizer)
        if not synth_busy and synthesizer is not None and hasattr(synthesizer, "unload_all"):
            try:
                synthesizer.unload_all()
            except Exception:
                pass

        if asr_engine is not None and hasattr(asr_engine, "unload"):
            asr_lock = getattr(asr_engine, "_lock", None)
            if asr_lock is None or asr_lock.acquire(blocking=False):
                try:
                    asr_engine.unload()
                except Exception:
                    pass
                finally:
                    if asr_lock is not None:
                        asr_lock.release()

        if vocal_separator is not None and hasattr(vocal_separator, "unload"):
            try:
                vocal_separator.unload()
            except Exception:
                pass

        if not synth_busy:
            try:
                RussianAccentizer.unload_all()
            except Exception:
                pass

        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass

        status = cls.get_vram_status()
        if synth_busy:
            return f"Кэш очищен (активная модель синтеза занята задачей). {status['formatted']}"
        return f"Память успешно очищена! Текущий статус: {status['formatted']}"

    @staticmethod
    def _is_temp_or_incomplete_file(file_path: Path) -> bool:
        name_low = file_path.name.lower()
        if name_low.endswith(_INCOMPLETE_SUFFIXES) or ".part." in name_low:
            return True
        parts_low = {p.lower() for p in file_path.parts}
        if "download" in parts_low and ".cache" in parts_low:
            return True
        return False

    @classmethod
    def _has_incomplete_files(cls, folder: Path) -> bool:
        if not folder.exists():
            return False
        for f in folder.rglob("*"):
            if f.is_file() and (
                f.name.lower().endswith((".incomplete", ".part"))
                or ".part." in f.name.lower()
            ):
                return True
        return False

    @classmethod
    def _cleanup_incomplete_downloads(cls, folder: Path) -> None:
        if not folder.exists():
            return
        for f in list(folder.rglob("*")):
            try:
                if f.is_file() and cls._is_temp_or_incomplete_file(f):
                    f.unlink(missing_ok=True)
            except Exception:
                pass
        cache_dl = folder / ".cache"
        if cache_dl.exists() and cache_dl.is_dir():
            shutil.rmtree(cache_dl, ignore_errors=True)

    @classmethod
    def _calc_dir_size_mb(cls, folder: Path) -> float:
        if not folder.exists():
            return 0.0
        total_bytes = 0
        for f in folder.rglob("*"):
            try:
                if f.is_file() and not cls._is_temp_or_incomplete_file(f):
                    total_bytes += f.stat().st_size
            except Exception:
                continue
        return round(total_bytes / (1024 * 1024), 1)

    @classmethod
    def _is_f5_downloaded(cls, f5_dir: Path) -> bool:
        if not f5_dir.exists() or cls._has_incomplete_files(f5_dir):
            return False
        has_large_safetensors = any(
            f.is_file() and f.stat().st_size > 1_100 * 1024 * 1024
            for f in f5_dir.rglob("*")
            if not cls._is_temp_or_incomplete_file(f)
        )
        return has_large_safetensors

    @classmethod
    def get_models_catalog_status(
        cls,
        active_whisper_size: str = "small",
        active_accent_model: Optional[str] = None,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        if not active_accent_model:
            active_accent_model = RussianAccentizer.get_active_engine_key()

        f5_dir = MODELS_DIR / "models--Misha24-10--F5-TTS_RUSSIAN"
        f5_size = cls._calc_dir_size_mb(f5_dir)
        f5_ready = cls._is_f5_downloaded(f5_dir)
        f5_in_vram = False
        silero_in_vram = False
        if synthesizer is not None and hasattr(synthesizer, "engines"):
            for k, eng in synthesizer.engines.items():
                if "F5-TTS" in k and hasattr(eng, "is_loaded") and eng.is_loaded():
                    f5_in_vram = True
                if "Silero" in k and hasattr(eng, "is_loaded") and eng.is_loaded():
                    silero_in_vram = True

        accentik_dir = MODELS_DIR / "accentik"
        accentik_size = cls._calc_dir_size_mb(accentik_dir)
        accentik_ready = (
            RussianAccentizer.is_accentik_downloaded()
            and not cls._has_incomplete_files(accentik_dir)
            and accentik_size > 80.0
        )
        accentik_in_vram = RussianAccentizer.is_engine_loaded("accentik")

        ruaccent_dir = MODELS_DIR / "ruaccent"
        ruaccent_size = cls._calc_dir_size_mb(ruaccent_dir)
        ruaccent_ready = (
            RussianAccentizer.is_ruaccent_downloaded()
            and not cls._has_incomplete_files(ruaccent_dir)
            and ruaccent_size > 25.0
        )
        ruaccent_in_vram = RussianAccentizer.is_engine_loaded("ruaccent")

        silero_path = MODELS_DIR / "silero_v5_ru.pt"
        silero_size = (
            round(silero_path.stat().st_size / (1024 * 1024), 1)
            if silero_path.exists()
            else 0.0
        )
        silero_ready = silero_size >= 30.0

        demucs_dir = MODELS_DIR / "torchaudio_demucs"
        demucs_size = cls._calc_dir_size_mb(demucs_dir)
        demucs_ready = (
            not cls._has_incomplete_files(demucs_dir)
            and demucs_size > 100.0
        )

        def _with_license(entry: Dict[str, Any]) -> Dict[str, Any]:
            lic = cls.get_model_license_info(entry["key"])
            entry["license_type"] = lic["license_type"]
            entry["license_badge"] = lic["short_badge"]
            entry["is_non_commercial"] = bool(lic["is_non_commercial"])
            entry["license_summary"] = lic["summary"]
            return entry

        catalog: List[Dict[str, Any]] = [
            _with_license(
                {
                    "key": "f5_tts_ru",
                    "whisper_size": "",
                    "accent_key": "",
                    "category": "TTS (Клонирование)",
                    "name": "F5-TTS Russian Base (Основная модель клонирования)",
                    "expected_size": "~1350 МБ",
                    "disk_size_mb": f5_size,
                    "is_downloaded": f5_ready,
                    "in_vram": f5_in_vram,
                    "is_active_whisper": False,
                    "is_active_accent": False,
                    "path": str(f5_dir),
                }
            ),
            _with_license(
                {
                    "key": "silero_ru",
                    "whisper_size": "",
                    "accent_key": "",
                    "category": "TTS (Быстрый синтез)",
                    "name": "Silero TTS v5 RU (Сверхбыстрый синтезатор книг и NPC)",
                    "expected_size": "~95 МБ",
                    "disk_size_mb": silero_size,
                    "is_downloaded": silero_ready,
                    "in_vram": silero_in_vram,
                    "is_active_whisper": False,
                    "is_active_accent": False,
                    "path": str(silero_path),
                }
            ),
            _with_license(
                {
                    "key": "accentik",
                    "whisper_size": "",
                    "accent_key": "accentik",
                    "category": "NLP (Ударения + ё)",
                    "name": "Accentik [TeraSpace/accentik] (Контекстная RuModernBERT ударений + и ё)",
                    "expected_size": "~140 МБ",
                    "disk_size_mb": accentik_size,
                    "is_downloaded": accentik_ready,
                    "in_vram": accentik_in_vram,
                    "is_active_whisper": False,
                    "is_active_accent": (active_accent_model == "accentik"),
                    "path": str(accentik_dir),
                }
            ),
            _with_license(
                {
                    "key": "ruaccent",
                    "whisper_size": "",
                    "accent_key": "ruaccent",
                    "category": "NLP (Ударения)",
                    "name": "RUAccent Turbo 3.1 (Нейросеть расстановки русских ударений +)",
                    "expected_size": "~120 МБ",
                    "disk_size_mb": ruaccent_size,
                    "is_downloaded": ruaccent_ready,
                    "in_vram": ruaccent_in_vram,
                    "is_active_whisper": False,
                    "is_active_accent": (active_accent_model == "ruaccent"),
                    "path": str(ruaccent_dir),
                }
            ),
            _with_license(
                {
                    "key": "vocal_separator",
                    "whisper_size": "",
                    "accent_key": "",
                    "category": "DSP (Очистка звука)",
                    "name": "Hybrid Demucs AI Isolation (Очистка голоса от музыки игры)",
                    "expected_size": "~320 МБ",
                    "disk_size_mb": demucs_size,
                    "is_downloaded": demucs_ready,
                    "in_vram": False,
                    "is_active_whisper": False,
                    "is_active_accent": False,
                    "path": str(demucs_dir),
                }
            ),
        ]

        whisper_expected_mb = {
            "tiny": "~75 МБ",
            "small": "~460 МБ",
            "medium": "~1500 МБ",
            "large-v3-turbo": "~1600 МБ",
        }
        for w_key, w_desc in WHISPER_MODEL_SIZES.items():
            w_dir = ASREngine.get_model_dir(w_key)
            w_size_mb = cls._calc_dir_size_mb(w_dir)
            w_ready = (
                ASREngine.is_model_downloaded(w_key)
                and not cls._has_incomplete_files(w_dir)
                and w_size_mb > 25.0
            )
            w_in_vram = bool(
                asr_engine is not None
                and getattr(asr_engine, "_model", None) is not None
                and getattr(asr_engine, "_loaded_size", None) == w_key
            )
            catalog.append(
                _with_license(
                    {
                        "key": f"faster_whisper:{w_key}",
                        "whisper_size": w_key,
                        "accent_key": "",
                        "category": "ASR (Распознавание)",
                        "name": f"Faster-Whisper [{w_key}] — {w_desc.split('—')[-1].strip().rstrip(')')}",
                        "expected_size": whisper_expected_mb.get(w_key, "~500 МБ"),
                        "disk_size_mb": w_size_mb,
                        "is_downloaded": w_ready,
                        "in_vram": w_in_vram,
                        "is_active_whisper": (w_key == active_whisper_size),
                        "is_active_accent": False,
                        "path": str(w_dir),
                    }
                )
            )

        return catalog

    @classmethod
    def get_finetuned_models_list(cls) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not DATASETS_DIR.exists():
            return results
        for ds_folder in sorted(DATASETS_DIR.iterdir()):
            if not ds_folder.is_dir():
                continue
            ckpt_dir = ds_folder / "checkpoints"
            if not ckpt_dir.exists():
                continue
            for ckpt_file in sorted(ckpt_dir.glob("model_finetuned.*")):
                size_mb = round(ckpt_file.stat().st_size / (1024 * 1024), 1)
                results.append(
                    {
                        "profile_name": ds_folder.name,
                        "filename": ckpt_file.name,
                        "path": str(ckpt_file),
                        "folder": str(ckpt_dir),
                        "size_mb": size_mb,
                    }
                )
        return results

    @classmethod
    def download_model(
        cls,
        model_key: str,
        whisper_size: str = "small",
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        def log(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        if model_key.startswith("faster_whisper:"):
            whisper_size = model_key.split(":", 1)[1]
            model_key = "faster_whisper"

        if model_key == "f5_tts_ru":
            f5_dir = MODELS_DIR / "models--Misha24-10--F5-TTS_RUSSIAN"
            cls._cleanup_incomplete_downloads(f5_dir)
            log("Скачивание и проверка весов F5-TTS Russian (~1.35 ГБ)...")
            from huggingface_hub import hf_hub_download

            ckpt = hf_hub_download(
                repo_id=F5_RU_REPO_ID,
                filename=F5_RU_CKPT_FILENAME,
                revision=F5_RU_REVISION,
                cache_dir=str(MODELS_DIR),
            )
            hf_hub_download(
                repo_id=F5_RU_REPO_ID,
                filename=F5_RU_VOCAB_FILENAME,
                revision=F5_RU_REVISION,
                cache_dir=str(MODELS_DIR),
            )
            log(f"Скачивание закреплённой ревизии вокодера Vocos ({VOCOS_REPO_ID})...")
            vocos_dir = MODELS_DIR / "vocos"
            if not revision_matches(vocos_dir, VOCOS_REVISION):
                download_pinned_snapshot(VOCOS_REPO_ID, VOCOS_REVISION, vocos_dir)
            return f"Модель F5-TTS Russian и вокодер готовы ({Path(ckpt).name})"

        if model_key == "faster_whisper":
            w_dir = ASREngine.get_model_dir(whisper_size)
            cls._cleanup_incomplete_downloads(w_dir)
            log(f"Скачивание весов Faster-Whisper ({whisper_size}) с HuggingFace...")
            dl_root = ASREngine.ensure_model_downloaded(whisper_size)
            cls._cleanup_incomplete_downloads(dl_root)
            return f"Модель Faster-Whisper ({whisper_size}) успешно скачана в {dl_root.name}"

        if model_key == "accentik":
            log("Скачивание нейросети ударений Accentik (TeraSpace/accentik, ~140 МБ)...")
            accentik_dir = MODELS_DIR / "accentik"
            accentik_dir.mkdir(parents=True, exist_ok=True)
            cls._cleanup_incomplete_downloads(accentik_dir)
            if not revision_matches(accentik_dir, ACCENTIK_REVISION):
                download_pinned_snapshot(ACCENTIK_REPO_ID, ACCENTIK_REVISION, accentik_dir)
            cls._cleanup_incomplete_downloads(accentik_dir)
            if not RussianAccentizer.is_accentik_downloaded():
                raise RuntimeError("Файлы модели Accentik скачались не полностью. Повторите попытку.")
            return f"Модель Accentik (TeraSpace/accentik) готова в {accentik_dir.name}"

        if model_key == "ruaccent":
            log("Скачивание словарей и весов RUAccent Turbo 3.1...")
            from ruaccent import RUAccent

            ruaccent_dir = MODELS_DIR / "ruaccent"
            cls._cleanup_incomplete_downloads(ruaccent_dir)
            workdir = str(ruaccent_dir)
            acc = RUAccent()
            try:
                acc.load(
                    omograph_model_size="turbo3.1",
                    use_dictionary=True,
                    tiny_mode=False,
                    workdir=workdir,
                )
            except Exception:
                acc.load(
                    omograph_model_size="turbo",
                    use_dictionary=True,
                    tiny_mode=False,
                    workdir=workdir,
                )
            del acc
            gc.collect()
            cls._cleanup_incomplete_downloads(ruaccent_dir)
            return f"Модель RUAccent готова в {ruaccent_dir.name}"

        if model_key == "silero_ru":
            log("Скачивание модели Silero TTS v5 RU (~95 МБ)...")
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            silero_file = MODELS_DIR / "silero_v5_ru.pt"
            sidecar = Path(str(silero_file) + ".sha256")
            min_valid_bytes = 30 * 1024 * 1024
            if silero_file.exists():
                try:
                    if silero_file.stat().st_size < min_valid_bytes:
                        raise RuntimeError("Файл Silero меньше ожидаемого минимального размера.")
                    verify_sha256(silero_file, SILERO_MODEL_SHA256, sidecar, create_sidecar=True)
                    _ = torch.package.PackageImporter(str(silero_file)).load_pickle("tts_models", "model")
                except Exception:
                    silero_file.unlink(missing_ok=True)
                    sidecar.unlink(missing_ok=True)

            if not silero_file.exists():
                tmp_pt = MODELS_DIR / f"silero_v5_ru.pt.part.{os.getpid()}.{int(time.time() * 1000)}"
                try:
                    torch.hub.download_url_to_file(SILERO_MODEL_URL, str(tmp_pt))
                    if not tmp_pt.exists() or tmp_pt.stat().st_size < min_valid_bytes:
                        raise RuntimeError("Скачанный файл Silero v5 повреждён или неполный.")
                    digest = verify_sha256(tmp_pt, SILERO_MODEL_SHA256)
                    _ = torch.package.PackageImporter(str(tmp_pt)).load_pickle("tts_models", "model")
                    os.replace(str(tmp_pt), str(silero_file))
                    write_sha256_sidecar(silero_file, digest)
                finally:
                    if tmp_pt.exists():
                        tmp_pt.unlink(missing_ok=True)
            return f"Модель Silero v5 RU сохранена и проверена SHA-256 ({silero_file.name})"

        if model_key == "vocal_separator":
            log("Скачивание модели AI-очистки голоса Hybrid Demucs...")
            import torchaudio

            demucs_dir = MODELS_DIR / "torchaudio_demucs"
            demucs_dir.mkdir(parents=True, exist_ok=True)
            cls._cleanup_incomplete_downloads(demucs_dir)
            torch.hub.set_dir(str(demucs_dir))
            bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
            model = bundle.get_model()
            del model
            gc.collect()
            return f"Модель очистки голоса Hybrid Demucs сохранена в {demucs_dir.name}"

        raise ValueError(f"Неизвестный ключ модели: {model_key}")

    @classmethod
    def delete_model_from_disk(
        cls,
        model_key: str,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ) -> str:
        cls.unload_specific_model(model_key, synthesizer=synthesizer, asr_engine=asr_engine)

        if model_key.startswith("faster_whisper:"):
            w_size = model_key.split(":", 1)[1]
            target = ASREngine.get_model_dir(w_size)
        elif model_key == "f5_tts_ru":
            target = MODELS_DIR / "models--Misha24-10--F5-TTS_RUSSIAN"
        elif model_key == "silero_ru":
            target = MODELS_DIR / "silero_v5_ru.pt"
        elif model_key == "accentik":
            target = MODELS_DIR / "accentik"
        elif model_key == "ruaccent":
            target = MODELS_DIR / "ruaccent"
        elif model_key == "vocal_separator":
            target = MODELS_DIR / "torchaudio_demucs"
        else:
            raise ValueError(f"Неизвестный ключ модели: {model_key}")

        if target.exists():
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink(missing_ok=True)
        if model_key == "silero_ru":
            Path(str(target) + ".sha256").unlink(missing_ok=True)
        return f"Модель «{model_key}» удалена с диска."

    @classmethod
    def load_specific_model(
        cls,
        model_key: str,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ) -> str:
        if model_key.startswith("faster_whisper:"):
            w_size = model_key.split(":", 1)[1]
            if asr_engine is not None:
                asr_engine.set_model_size(w_size)
                asr_engine.load()
                return f"Модель Faster-Whisper [{w_size}] загружена в видеопамять (VRAM)."

        if model_key == "f5_tts_ru" and synthesizer is not None:
            if cls._is_synthesizer_busy(synthesizer):
                raise RuntimeError("Синтезатор сейчас занят выполнением задачи.")
            for k, eng in synthesizer.engines.items():
                if "F5-TTS" in k:
                    eng.load()
                    return "Модель F5-TTS Russian Base загружена в видеопамять (VRAM)."

        if model_key == "silero_ru" and synthesizer is not None:
            if cls._is_synthesizer_busy(synthesizer):
                raise RuntimeError("Синтезатор сейчас занят выполнением задачи.")
            for k, eng in synthesizer.engines.items():
                if "Silero" in k:
                    eng.load()
                    return "Модель Silero TTS v5 RU загружена в память."

        if model_key in ("accentik", "ruaccent"):
            loaded_title = RussianAccentizer.load_engine(model_key)
            return f"Модель ударений {loaded_title} загружена в память."

        return "Модель проверена и готова к работе."

    @classmethod
    def unload_specific_model(
        cls,
        model_key: str,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ) -> str:
        if model_key.startswith("faster_whisper:") and asr_engine is not None:
            asr_engine.unload()
            return "Faster-Whisper выгружена из памяти."

        if model_key == "f5_tts_ru" and synthesizer is not None:
            if cls._is_synthesizer_busy(synthesizer):
                raise RuntimeError(
                    "Нельзя выгрузить F5-TTS во время активного синтеза речи. Сначала остановите задачу."
                )
            for k, eng in synthesizer.engines.items():
                if "F5-TTS" in k:
                    eng.unload()
            return "F5-TTS выгружена из памяти."

        if model_key == "silero_ru" and synthesizer is not None:
            if cls._is_synthesizer_busy(synthesizer):
                raise RuntimeError(
                    "Нельзя выгрузить Silero TTS во время активного синтеза речи. Сначала остановите задачу."
                )
            for k, eng in synthesizer.engines.items():
                if "Silero" in k:
                    eng.unload()
            return "Silero TTS выгружена из памяти."

        if model_key in ("accentik", "ruaccent"):
            RussianAccentizer.unload_engine(model_key)
            return f"Модель ударений «{model_key}» выгружена из памяти."

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return "Память освобождена."
