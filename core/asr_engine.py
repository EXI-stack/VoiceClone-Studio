import gc
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

from config import MODELS_DIR, WHISPER_MODEL_REVISIONS
from core.model_integrity import revision_matches, write_revision_marker

WHISPER_HF_REPOS: Dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo",
}

_MIN_MODEL_BIN_BYTES = 30 * 1024 * 1024


class ASREngine:

    def __init__(self, model_size: str = "small"):
        self.model_size = model_size or "small"
        self._loaded_size: Optional[str] = None
        self._loaded_device: str = "cpu"
        self._model = None
        self._lock = threading.RLock()

    @staticmethod
    def get_model_dir(model_size: str) -> Path:
        return MODELS_DIR / f"whisper_{model_size}"

    @staticmethod
    def _is_valid_model_folder(folder: Path) -> bool:
        model_bin = folder / "model.bin"
        config_json = folder / "config.json"
        if not model_bin.exists() or not config_json.exists():
            return False
        try:
            return model_bin.stat().st_size >= _MIN_MODEL_BIN_BYTES and config_json.stat().st_size > 10
        except Exception:
            return False

    @classmethod
    def is_model_downloaded(cls, model_size: str) -> bool:
        dl_root = cls.get_model_dir(model_size)
        revision = WHISPER_MODEL_REVISIONS.get(model_size)
        if not dl_root.exists() or not revision_matches(dl_root, revision):
            return False
        if cls._is_valid_model_folder(dl_root):
            return True
        for candidate_bin in dl_root.rglob("model.bin"):
            if cls._is_valid_model_folder(candidate_bin.parent):
                return True
        return False

    @classmethod
    def ensure_model_downloaded(cls, model_size: str) -> Path:
        dl_root = cls.get_model_dir(model_size)
        dl_root.mkdir(parents=True, exist_ok=True)
        revision = WHISPER_MODEL_REVISIONS.get(model_size)
        if not revision:
            raise RuntimeError(f"Для Faster-Whisper '{model_size}' не закреплена ревизия в config.py.")
        has_current_revision = revision_matches(dl_root, revision)
        if has_current_revision and cls._is_valid_model_folder(dl_root):
            return dl_root
        if has_current_revision:
            for candidate_bin in dl_root.rglob("model.bin"):
                if cls._is_valid_model_folder(candidate_bin.parent):
                    return candidate_bin.parent
        else:
            # Old/untracked downloads may not match the pinned commit. Re-download
            # into the same local_dir so Hugging Face updates files from that revision.
            pass
        for candidate_bin in dl_root.rglob("model.bin"):
            try:
                if candidate_bin.stat().st_size < _MIN_MODEL_BIN_BYTES:
                    candidate_bin.unlink(missing_ok=True)
            except Exception:
                pass

        from huggingface_hub import snapshot_download

        repo_id = WHISPER_HF_REPOS.get(model_size, f"Systran/faster-whisper-{model_size}")
        kwargs = {"repo_id": repo_id, "revision": revision, "local_dir": str(dl_root)}
        try:
            snapshot_download(**kwargs)
        except TypeError:
            kwargs["local_dir_use_symlinks"] = False
            snapshot_download(**kwargs)
        write_revision_marker(dl_root, revision)

        if cls._is_valid_model_folder(dl_root):
            return dl_root
        for candidate_bin in dl_root.rglob("model.bin"):
            if cls._is_valid_model_folder(candidate_bin.parent):
                return candidate_bin.parent
        return dl_root

    def set_model_size(self, new_size: str) -> None:
        if not new_size:
            return
        with self._lock:
            if new_size != self.model_size:
                self.unload()
                self.model_size = new_size

    def is_loaded(self) -> bool:
        return self._model is not None and self._loaded_size == self.model_size

    def load(self, force_cpu: bool = False) -> None:
        with self._lock:
            if (
                self._model is not None
                and self._loaded_size == self.model_size
                and (not force_cpu or self._loaded_device == "cpu")
            ):
                return
            self.unload()
            from faster_whisper import WhisperModel

            model_dir = self.ensure_model_downloaded(self.model_size)
            has_cuda = torch.cuda.is_available() and not force_cpu

            candidates: List[Tuple[str, str]] = []
            if has_cuda:
                candidates.extend(
                    [
                        ("cuda", "float16"),
                        ("cuda", "int8"),
                        ("cuda", "float32"),
                    ]
                )
            candidates.extend(
                [
                    ("cpu", "int8"),
                    ("cpu", "float32"),
                ]
            )

            last_exc: Optional[Exception] = None
            for dev, comp_type in candidates:
                try:
                    self._model = WhisperModel(
                        str(model_dir),
                        device=dev,
                        compute_type=comp_type,
                        cpu_threads=4,
                    )
                    self._loaded_size = self.model_size
                    self._loaded_device = dev
                    return
                except Exception as exc:
                    last_exc = exc
                    continue

            if last_exc is not None:
                raise RuntimeError(f"Не удалось инициализировать Faster-Whisper ({self.model_size}): {last_exc}")

    def transcribe_with_timestamps(
        self,
        audio_path: Path,
        language: Optional[str] = "ru",
    ) -> Tuple[str, List[Dict[str, Any]]]:
        audio_path = Path(audio_path)
        if not audio_path.exists() or audio_path.stat().st_size < 100:
            return "", []

        with self._lock:
            self.load(force_cpu=False)
            for attempt in range(2):
                try:
                    segments_gen, _ = self._model.transcribe(
                        str(audio_path),
                        language=language,
                        beam_size=5,
                        vad_filter=True,
                        vad_parameters=dict(min_silence_duration_ms=350, speech_pad_ms=250),
                    )
                    seg_list: List[Dict[str, Any]] = []
                    text_parts: List[str] = []
                    for seg in segments_gen:
                        txt = seg.text.strip()
                        if txt:
                            text_parts.append(txt)
                            seg_list.append(
                                {
                                    "start": float(seg.start),
                                    "end": float(seg.end),
                                    "text": txt,
                                }
                            )
                    return " ".join(text_parts).strip(), seg_list
                except Exception as exc:
                    if attempt == 0 and self._loaded_device == "cuda":
                        print(
                            f"[ASREngine] Сбой CUDA при транскрибации ({exc}), повтор на CPU (int8)..."
                        )
                        self.load(force_cpu=True)
                        continue
                    raise
        return "", []

    def transcribe(self, audio_path: Path, language: Optional[str] = "ru") -> str:
        text, _ = self.transcribe_with_timestamps(audio_path, language=language)
        return text

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                try:
                    del self._model
                except Exception:
                    pass
                self._model = None
                self._loaded_size = None
                self._loaded_device = "cpu"
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass