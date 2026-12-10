from collections import OrderedDict
import gc
import hashlib
import inspect
import os
import random
import re
import shutil
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np
import soundfile as sf
import torch
import torchaudio

from config import (
    CHUNK_MAX_CHARS,
    CHUNK_MIN_CHARS,
    CROSSFADE_MS,
    DEFAULT_CFG_STRENGTH,
    DEFAULT_EMOTION_CATEGORIES,
    DEFAULT_SAMPLE_RATE,
    F5_RU_CKPT_FILENAME,
    F5_RU_REPO_ID,
    F5_RU_VOCAB_FILENAME,
    F5_RU_REVISION,
    MODELS_DIR,
    VOCOS_REPO_ID,
    VOCOS_REVISION,
    SILERO_MODEL_SHA256,
    SILERO_MODEL_URL,
    PARAGRAPH_PAUSE_MS,
    SENTENCE_PAUSE_MS,
    TARGET_RMS,
    TEMP_DIR,
)
from core.audio_matching import AudioMatcherAndExporter
from core.audio_processor import AudioPreprocessor, LongAudioStitcher
from core.text_processor import LongTextProcessor, TextChunk
from core.model_integrity import (
    download_pinned_snapshot, revision_matches, verify_sha256, write_sha256_sidecar,
)
from database import DatabaseManager


_orig_torchaudio_load = torchaudio.load


def _safe_torchaudio_load(filepath, *args, **kwargs):
    try:
        return _orig_torchaudio_load(filepath, *args, **kwargs)
    except Exception:
        wav, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
        tensor = torch.from_numpy(wav.T.copy())
        return tensor, sr


torchaudio.load = _safe_torchaudio_load


def _time_stretch_pitch_preserving(wav: np.ndarray, sr: int, speed: float) -> np.ndarray:
    if abs(speed - 1.0) <= 0.02 or len(wav) < int(sr * 0.15):
        return wav

    speed = float(np.clip(speed, 0.5, 2.0))
    win_size = int(sr * 0.030)
    if win_size < 64:
        win_size = 64
    hop_syn = win_size // 2
    hop_ana = max(1, int(round(hop_syn * speed)))
    search_range = max(8, win_size // 4)

    window = np.hanning(win_size).astype(np.float32)
    out_len = int(round(len(wav) / speed)) + win_size
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    ana_pos = 0
    syn_pos = 0
    max_ana = len(wav) - win_size

    while ana_pos < max_ana and syn_pos + win_size < out_len:
        if syn_pos > 0:
            natural_seg = out[syn_pos : syn_pos + hop_syn]
            best_offset = 0
            best_corr = -1e18
            s_start = max(0, ana_pos - search_range)
            s_end = min(max_ana, ana_pos + search_range)
            step = max(1, search_range // 16)
            for cand in range(s_start, s_end + 1, step):
                seg = wav[cand : cand + hop_syn]
                corr = float(np.dot(natural_seg, seg))
                if corr > best_corr:
                    best_corr = corr
                    best_offset = cand - ana_pos
            chosen_ana = max(0, min(max_ana, ana_pos + best_offset))
        else:
            chosen_ana = ana_pos

        frame = wav[chosen_ana : chosen_ana + win_size] * window
        out[syn_pos : syn_pos + win_size] += frame
        norm[syn_pos : syn_pos + win_size] += window ** 2

        ana_pos = chosen_ana + hop_ana
        syn_pos += hop_syn

    valid = norm > 1e-6
    out[valid] /= norm[valid]
    actual_end = min(out_len, syn_pos + hop_syn)
    return out[:actual_end].astype(np.float32)


class BaseTTSEngine(ABC):
    name: str = "base"

    @abstractmethod
    def load(self, custom_ckpt: str = "", custom_vocab: str = "") -> None:
        pass

    @abstractmethod
    def synthesize_chunk(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        pass

    @abstractmethod
    def unload(self) -> None:
        pass


class F5TTSRussianEngine(BaseTTSEngine):
    name = "F5-TTS Russian (Нейросеть: Zero-Shot + Fine-Tuned)"
    _PROMPT_CACHE_MAX = 16

    def __init__(self):
        self._f5 = None
        self._loaded_ckpt_key: Optional[str] = None
        self._last_req_tuple: Optional[Tuple[str, str, float]] = None
        self._base_resolved_paths: Optional[Tuple[str, str]] = None
        self._prompt_lru: "OrderedDict[str, Tuple[Path, str]]" = OrderedDict()
        self._infer_accepts_progress: Optional[bool] = None

    def is_loaded(self) -> bool:
        return self._f5 is not None

    def _download_hf_file_cached(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        try:
            return str(
                hf_hub_download(
                    repo_id=F5_RU_REPO_ID,
                    filename=filename,
                    revision=F5_RU_REVISION,
                    cache_dir=str(MODELS_DIR),
                    local_files_only=True,
                )
            )
        except Exception:
            return str(
                hf_hub_download(
                    repo_id=F5_RU_REPO_ID,
                    filename=filename,
                    revision=F5_RU_REVISION,
                    cache_dir=str(MODELS_DIR),
                    local_files_only=False,
                )
            )

    def _resolve_weights(self, custom_ckpt: str = "", custom_vocab: str = "") -> Tuple[str, str]:
        if custom_ckpt and Path(custom_ckpt).exists():
            vocab = custom_vocab if (custom_vocab and Path(custom_vocab).exists()) else ""
            if not vocab:
                if self._base_resolved_paths and Path(self._base_resolved_paths[1]).exists():
                    vocab = self._base_resolved_paths[1]
                else:
                    vocab = self._download_hf_file_cached(F5_RU_VOCAB_FILENAME)
            return str(custom_ckpt), str(vocab)

        if (
            self._base_resolved_paths
            and Path(self._base_resolved_paths[0]).exists()
            and Path(self._base_resolved_paths[1]).exists()
        ):
            return self._base_resolved_paths

        ckpt_path = self._download_hf_file_cached(F5_RU_CKPT_FILENAME)
        vocab_path = self._download_hf_file_cached(F5_RU_VOCAB_FILENAME)
        self._base_resolved_paths = (ckpt_path, vocab_path)
        return self._base_resolved_paths

    def load(self, custom_ckpt: str = "", custom_vocab: str = "") -> None:
        custom_ckpt_str = str(custom_ckpt or "").strip()
        custom_vocab_str = str(custom_vocab or "").strip()
        custom_mtime = (
            Path(custom_ckpt_str).stat().st_mtime
            if (custom_ckpt_str and Path(custom_ckpt_str).exists())
            else 0.0
        )
        req_tuple = (custom_ckpt_str, custom_vocab_str, custom_mtime)
        if self._f5 is not None and self._last_req_tuple == req_tuple:
            return
        ckpt_file, vocab_file = self._resolve_weights(custom_ckpt_str, custom_vocab_str)
        mtime = Path(ckpt_file).stat().st_mtime if Path(ckpt_file).exists() else 0.0
        ckpt_key = f"{ckpt_file}::{vocab_file}::{mtime}"
        if self._f5 is not None and self._loaded_ckpt_key == ckpt_key:
            self._last_req_tuple = req_tuple
            return

        self.unload()
        from f5_tts.api import F5TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        vocos_dir = MODELS_DIR / "vocos"
        if not revision_matches(vocos_dir, VOCOS_REVISION):
            download_pinned_snapshot(VOCOS_REPO_ID, VOCOS_REVISION, vocos_dir)
        self._f5 = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=ckpt_file,
            vocab_file=vocab_file,
            vocoder_local_path=str(vocos_dir),
            device=device,
        )
        self._loaded_ckpt_key = ckpt_key
        self._last_req_tuple = req_tuple

    @staticmethod
    def _extract_aligned_prefix_text(full_text: str, ratio: float) -> str:
        full_text = full_text.strip()
        if not full_text or ratio >= 0.96:
            return full_text

        target_pos = int(round(len(full_text) * ratio))
        tolerance = max(12, int(len(full_text) * 0.22))
        best_end = -1
        best_dist = 10**9

        for match in re.finditer(r"[.!?…,:;—\-]+", full_text):
            end_idx = match.end()
            dist = abs(end_idx - target_pos)
            weight = dist * (0.8 if match.group(0)[0] in ".!?…" else 1.0)
            if dist <= tolerance and weight < best_dist:
                best_dist = weight
                best_end = end_idx

        if best_end > 5:
            matched = full_text[:best_end].strip()
        else:
            space_pos = full_text.rfind(" ", 0, max(10, target_pos))
            matched = full_text[:space_pos].strip() if space_pos > 0 else full_text[:target_pos].strip()

        matched = matched.rstrip("+").strip()
        if matched and matched[-1] not in ".!?…":
            matched += "."
        return matched

    def _prepare_matched_prompt(self, ref_audio_path: Path, ref_text: str) -> Tuple[Path, str]:
        mtime = ref_audio_path.stat().st_mtime if ref_audio_path.exists() else 0.0
        cache_key = f"{ref_audio_path.resolve()}::{mtime}::{ref_text}"
        if cache_key in self._prompt_lru:
            cached_wav, cached_txt = self._prompt_lru.pop(cache_key)
            if cached_wav.exists():
                self._prompt_lru[cache_key] = (cached_wav, cached_txt)
                return cached_wav, cached_txt

        wav, sr = AudioPreprocessor.load_audio(ref_audio_path, DEFAULT_SAMPLE_RATE)
        total_dur = len(wav) / float(sr)

        if total_dur <= 14.5:
            clean_text = ref_text.strip()
            if clean_text and clean_text[-1] not in ".!?…":
                clean_text += "."
            clean_text += " "
            self._prompt_lru[cache_key] = (ref_audio_path, clean_text)
            while len(self._prompt_lru) > self._PROMPT_CACHE_MAX:
                self._prompt_lru.popitem(last=False)
            return ref_audio_path, clean_text

        clips = AudioPreprocessor.split_by_silence(wav, sr, min_len_s=5.5, max_len_s=11.5)
        first_clip = clips[0] if clips else wav[: int(10.5 * sr)]
        clip_dur = len(first_clip) / float(sr)
        abs_full = np.abs(wav)
        voiced_full = float(np.sum(abs_full > 0.015))
        voiced_clip = float(np.sum(np.abs(first_clip) > 0.015))
        if voiced_full > 100:
            ratio = min(1.0, voiced_clip / voiced_full)
        else:
            ratio = min(1.0, clip_dur / max(0.1, total_dur))

        matched_text = self._extract_aligned_prefix_text(ref_text, ratio) + " "

        key_hash = hashlib.sha1(cache_key.encode("utf-8", errors="ignore")).hexdigest()[:12]
        prompt_wav_path = TEMP_DIR / f"f5_prompt_{key_hash}.wav"
        sf.write(str(prompt_wav_path), first_clip, sr, subtype="PCM_16")

        self._prompt_lru[cache_key] = (prompt_wav_path, matched_text)
        while len(self._prompt_lru) > self._PROMPT_CACHE_MAX:
            _, (old_path, _) = self._prompt_lru.popitem(last=False)
            if old_path != ref_audio_path and old_path.parent == TEMP_DIR:
                old_path.unlink(missing_ok=True)

        return prompt_wav_path, matched_text

    def purge_profile_cache(
        self,
        target_paths: List[Path],
        ckpt_path: Optional[Path] = None,
    ) -> int:
        removed_temp = 0
        resolved_targets: List[Path] = []
        for tp in target_paths:
            try:
                resolved_targets.append(Path(tp).resolve())
            except Exception:
                pass

        temp_root = TEMP_DIR.resolve()
        for cache_key in list(self._prompt_lru.keys()):
            ref_str = cache_key.split("::", 1)[0]
            try:
                ref_p = Path(ref_str).resolve()
            except Exception:
                continue

            matched = any(
                ref_p == t or t in ref_p.parents
                for t in resolved_targets
            )
            if matched:
                prompt_wav, _ = self._prompt_lru.pop(cache_key)
                try:
                    pw_res = prompt_wav.resolve()
                    if pw_res.parent == temp_root and pw_res.exists():
                        pw_res.unlink(missing_ok=True)
                        removed_temp += 1
                except Exception:
                    pass

        if ckpt_path is not None and self._f5 is not None:
            try:
                ckpt_res = Path(ckpt_path).resolve()
                loaded_ckpt_str = (self._loaded_ckpt_key or "").split("::", 1)[0]
                req_ckpt_str = self._last_req_tuple[0] if self._last_req_tuple else ""
                for candidate in (loaded_ckpt_str, req_ckpt_str):
                    if candidate and Path(candidate).resolve() == ckpt_res:
                        self.unload()
                        break
            except Exception:
                pass

        return removed_temp

    def synthesize_chunk(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        if self._f5 is None:
            self.load()

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        prompt_wav, prompt_text = self._prepare_matched_prompt(ref_audio_path, ref_text)
        from f5_tts.infer.utils_infer import infer_process

        if self._infer_accepts_progress is None:
            try:
                sig = inspect.signature(infer_process)
                self._infer_accepts_progress = "progress" in sig.parameters
            except Exception:
                self._infer_accepts_progress = False

        infer_kwargs = {
            "show_info": lambda *a, **k: None,
            "target_rms": float(TARGET_RMS),
            "cross_fade_duration": 0.12,
            "nfe_step": int(nfe_step),
            "cfg_strength": float(cfg_strength),
            "speed": float(speed),
            "device": self._f5.device,
        }
        if self._infer_accepts_progress:
            infer_kwargs["progress"] = None

        with torch.inference_mode():
            wav, sr, _ = infer_process(
                str(prompt_wav),
                prompt_text,
                text,
                self._f5.ema_model,
                self._f5.vocoder,
                self._f5.mel_spec_type,
                **infer_kwargs,
            )

        wav_np = np.asarray(wav, dtype=np.float32)
        if wav_np.ndim > 1:
            wav_np = np.mean(wav_np, axis=-1, dtype=np.float32)
        return wav_np, int(sr)

    def unload(self) -> None:
        if self._f5 is not None:
            del self._f5
            self._f5 = None
            self._loaded_ckpt_key = None
            self._last_req_tuple = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class SileroV5RussianEngine(BaseTTSEngine):
    name = "Silero TTS v5 RU (Сверхбыстрый синтез: Книги и NPC)"
    _MIN_VALID_PT_BYTES = 30 * 1024 * 1024

    def __init__(self):
        self._model = None
        self._sr = 48000

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, custom_ckpt: str = "", custom_vocab: str = "") -> None:
        if self._model is not None:
            return
        local_pt = MODELS_DIR / "silero_v5_ru.pt"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        sidecar = Path(str(local_pt) + ".sha256")
        if local_pt.exists() and local_pt.stat().st_size < self._MIN_VALID_PT_BYTES:
            local_pt.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if local_pt.exists():
            try:
                verify_sha256(local_pt, SILERO_MODEL_SHA256, sidecar, create_sidecar=True)
                self._model = torch.package.PackageImporter(str(local_pt)).load_pickle("tts_models", "model")
                self._model.to(device)
                return
            except Exception:
                local_pt.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                self._model = None

        tmp_pt = MODELS_DIR / f"silero_v5_ru.pt.part.{os.getpid()}.{int(time.time() * 1000)}"
        try:
            torch.hub.download_url_to_file(SILERO_MODEL_URL, str(tmp_pt))
            if not tmp_pt.exists() or tmp_pt.stat().st_size < self._MIN_VALID_PT_BYTES:
                raise RuntimeError("Скачанный файл модели Silero v5 повреждён или неполный.")
            digest = verify_sha256(tmp_pt, SILERO_MODEL_SHA256)
            loaded_model = torch.package.PackageImporter(str(tmp_pt)).load_pickle("tts_models", "model")
            os.replace(str(tmp_pt), str(local_pt))
            write_sha256_sidecar(local_pt, digest)
            self._model = loaded_model
            self._model.to(device)
        finally:
            if tmp_pt.exists():
                tmp_pt.unlink(missing_ok=True)

    @staticmethod
    def _pick_silero_speaker(ref_audio_path: Path) -> str:
        try:
            wav, sr = AudioPreprocessor.load_audio(ref_audio_path, 16000)
            if len(wav) > 1600:
                freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
                mag = np.abs(np.fft.rfft(wav))
                voice_band = (freqs >= 80) & (freqs <= 400)
                if np.any(voice_band) and np.sum(mag[voice_band]) > 0:
                    dom_f = freqs[voice_band][int(np.argmax(mag[voice_band]))]
                    if dom_f > 170.0:
                        return "xenia"
            return "aidar"
        except Exception:
            return "aidar"

    def synthesize_chunk(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        if self._model is None:
            self.load()
        clean_text = re.sub(r"\+(?![АЕЁИОУЫЭЮЯаеёиоуыэюя])", "", text)
        speaker = self._pick_silero_speaker(ref_audio_path)

        audio_tensor = self._model.apply_tts(
            text=clean_text,
            speaker=speaker,
            sample_rate=self._sr,
            put_accent=True,
            put_yo=True,
        )
        wav_np = audio_tensor.detach().cpu().numpy().astype(np.float32)
        if abs(speed - 1.0) > 0.03 and len(wav_np) > 200:
            wav_np = _time_stretch_pitch_preserving(wav_np, self._sr, speed)
        return wav_np, self._sr

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class XTTSv2Engine(BaseTTSEngine):
    name = "XTTS-v2 Multilingual (Coqui TTS)"

    def __init__(self):
        self._tts = None

    def is_loaded(self) -> bool:
        return self._tts is not None

    def load(self, custom_ckpt: str = "", custom_vocab: str = "") -> None:
        if self._tts is not None:
            return
        from TTS.api import TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    def synthesize_chunk(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        if self._tts is None:
            self.load()

        if seed is not None:
            torch.manual_seed(int(seed))

        clean_text = text.replace("+", "")
        refs_dir = ref_audio_path.parent / "refs"
        speaker_wav_arg = str(ref_audio_path)
        if refs_dir.exists():
            multi_files = sorted(str(p) for p in refs_dir.glob("*.wav") if p.stat().st_size > 1000)
            if len(multi_files) > 1:
                speaker_wav_arg = multi_files[:15]

        with tempfile.NamedTemporaryFile(suffix=".wav", dir=str(TEMP_DIR), delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            self._tts.tts_to_file(
                text=clean_text,
                speaker_wav=speaker_wav_arg,
                language="ru",
                speed=float(speed),
                file_path=str(tmp_path),
            )
            wav, sr = AudioPreprocessor.load_audio(tmp_path, DEFAULT_SAMPLE_RATE)
            return wav, sr
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def unload(self) -> None:
        if self._tts is not None:
            del self._tts
            self._tts = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class OfflineFallbackEngine(BaseTTSEngine):
    name = "Системный Offline TTS (Тестовый режим без GPU)"

    def load(self, custom_ckpt: str = "", custom_vocab: str = "") -> None:
        pass

    def synthesize_chunk(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        clean_text = text.replace("+", "")
        with tempfile.NamedTemporaryFile(suffix=".wav", dir=str(TEMP_DIR), delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            import pyttsx3

            engine = pyttsx3.init()
            rate = int(175 * speed)
            engine.setProperty("rate", rate)
            for v in engine.getProperty("voices"):
                if "ru" in v.id.lower() or "irina" in v.name.lower() or "pavel" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
            engine.save_to_file(clean_text, str(tmp_path))
            engine.runAndWait()
            if tmp_path.exists() and tmp_path.stat().st_size > 100:
                wav, sr = AudioPreprocessor.load_audio(tmp_path, DEFAULT_SAMPLE_RATE)
                return wav, sr
            raise RuntimeError("Системный синтезатор pyttsx3 создал пустой аудиофайл.")
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось выполнить синтез через системный Offline TTS (pyttsx3): {exc}"
            ) from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def unload(self) -> None:
        pass


class LongFormSynthesizer:
    def __init__(self):
        self.engines: Dict[str, BaseTTSEngine] = {
            F5TTSRussianEngine.name: F5TTSRussianEngine(),
            SileroV5RussianEngine.name: SileroV5RussianEngine(),
            XTTSv2Engine.name: XTTSv2Engine(),
            OfflineFallbackEngine.name: OfflineFallbackEngine(),
        }
        self.active_engine_name: Optional[str] = None
        self.text_processor = LongTextProcessor()
        self._cancel_requested = False
        self._synth_lock = threading.RLock()
        self._active_cancel_event: Optional[threading.Event] = None

    def cancel(self) -> None:
        self._cancel_requested = True
        ev = self._active_cancel_event
        if ev is not None:
            ev.set()

    def _is_cancelled(self, cancel_event: Optional[threading.Event] = None) -> bool:
        if self._cancel_requested:
            return True
        if cancel_event is not None and cancel_event.is_set():
            return True
        return False

    def unload_all(self) -> None:
        with self._synth_lock:
            for eng in self.engines.values():
                eng.unload()
            self.active_engine_name = None

    def cleanup_profile_cache(
        self,
        profile: Dict,
        extra_paths: Optional[List[Path]] = None,
    ) -> int:
        removed = 0
        target_paths: List[Path] = list(extra_paths or [])
        ref_str = str(profile.get("ref_audio_path") or "").strip()
        if ref_str:
            ref_p = Path(ref_str)
            target_paths.append(ref_p)
            target_paths.append(ref_p.parent)

        for bucket in profile.get("emotion_buckets") or []:
            b_ref = str(bucket.get("ref_audio_path") or "").strip()
            if b_ref:
                target_paths.append(Path(b_ref))

        ds_str = str(profile.get("dataset_dir") or "").strip()
        if ds_str:
            target_paths.append(Path(ds_str))

        ckpt_str = str(profile.get("finetuned_ckpt_path") or "").strip()
        ckpt_path = Path(ckpt_str) if ckpt_str else None

        f5_eng = self.engines.get(F5TTSRussianEngine.name)
        acquired = self._synth_lock.acquire(blocking=False)
        try:
            if acquired and isinstance(f5_eng, F5TTSRussianEngine):
                removed += f5_eng.purge_profile_cache(target_paths=target_paths, ckpt_path=ckpt_path)
        finally:
            if acquired:
                self._synth_lock.release()

        prof_id = profile.get("id")
        if prof_id is not None and TEMP_DIR.exists():
            for cache_dir in TEMP_DIR.glob(f"synth_cache_p{prof_id}_*"):
                try:
                    if cache_dir.is_dir():
                        shutil.rmtree(cache_dir, ignore_errors=True)
                        removed += 1
                except Exception:
                    pass

        return removed

    @staticmethod
    def _resolve_emotion_ref(profile: Dict, emotion_name: str) -> Tuple[Path, str]:
        return DatabaseManager.resolve_emotion_ref_from_profile(profile, emotion_name)

    @staticmethod
    def _is_chunk_audio_healthy(wav: np.ndarray, sr: int, text: str) -> bool:
        if wav is None or len(wav) < int(sr * 0.12):
            return False
        if not np.all(np.isfinite(wav)):
            return False
        rms = float(np.sqrt(np.mean(np.square(wav))))
        if rms < 0.0015:
            return False
        min_expected_sec = max(0.18, len(text.strip()) * 0.018)
        max_expected_sec = max(12.0, len(text.strip()) * 0.35)
        dur = len(wav) / float(sr)
        return min_expected_sec <= dur <= max_expected_sec

    def synthesize_long_text(
        self,
        engine_name: str,
        profile: Dict,
        raw_text: str,
        output_path: Path,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        sentence_pause_ms: int = SENTENCE_PAUSE_MS,
        paragraph_pause_ms: int = PARAGRAPH_PAUSE_MS,
        crossfade_ms: int = CROSSFADE_MS,
        apply_accents: bool = True,
        use_finetuned_weights: bool = True,
        emotion_category: str = DEFAULT_EMOTION_CATEGORIES[0],
        multi_speaker_mode: bool = False,
        speaker_profiles_map: Optional[Dict[str, Dict]] = None,
        lexicon_rules: Optional[List[Dict]] = None,
        takes_count: int = 1,
        eq_reference_wav_path: Optional[Path] = None,
        export_sr: int = DEFAULT_SAMPLE_RATE,
        export_format: str = "wav",
        export_channels: int = 1,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        quality_retries: int = 1,
    ) -> Tuple[Path, float, List[Path]]:
        with self._synth_lock:
            self._active_cancel_event = cancel_event
            if cancel_event is not None and cancel_event.is_set():
                self._cancel_requested = True
                raise InterruptedError("Задача была отменена до начала синтеза.")
            self._cancel_requested = False
            resolved_engine_name = (
                engine_name if engine_name in self.engines else F5TTSRussianEngine.name
            )
            if self.active_engine_name and self.active_engine_name != resolved_engine_name:
                prev_eng = self.engines.get(self.active_engine_name)
                if prev_eng is not None:
                    prev_eng.unload()

            engine = self.engines[resolved_engine_name]
            self.active_engine_name = resolved_engine_name

            if resolved_engine_name == XTTSv2Engine.name:
                eff_max_chars = min(CHUNK_MAX_CHARS, 150)
                eff_min_chars = min(CHUNK_MIN_CHARS, 24)
            else:
                eff_max_chars = CHUNK_MAX_CHARS
                eff_min_chars = CHUNK_MIN_CHARS

            allowed_emotions: Set[str] = set(DEFAULT_EMOTION_CATEGORIES)
            for b in profile.get("emotion_buckets") or []:
                if b.get("category_name"):
                    allowed_emotions.add(str(b["category_name"]))
            if speaker_profiles_map:
                for sp_prof in speaker_profiles_map.values():
                    for b in sp_prof.get("emotion_buckets") or []:
                        if b.get("category_name"):
                            allowed_emotions.add(str(b["category_name"]))

            chunks: List[TextChunk] = self.text_processor.split_into_chunks(
                raw_text,
                max_chars=eff_max_chars,
                min_chars=eff_min_chars,
                apply_accents=False,
                multi_speaker_mode=multi_speaker_mode,
                default_emotion=emotion_category,
                lexicon_rules=lexicon_rules,
                allowed_emotions=allowed_emotions,
            )
            if not chunks:
                raise ValueError("Текст для озвучивания пуст.")

            do_accents = bool(
                apply_accents
                and (
                    resolved_engine_name == F5TTSRussianEngine.name
                    or resolved_engine_name == SileroV5RussianEngine.name
                )
            )
            if do_accents:
                for ch in chunks:
                    ch.text = self.text_processor.accentizer.process(ch.text, force=False)

            ref_text_cache: Dict[str, str] = {}
            takes_count = max(1, min(5, int(takes_count)))
            all_takes_paths: List[Path] = []
            primary_out_path = output_path
            primary_duration = 0.0

            total_steps = len(chunks) * takes_count
            global_step = 0
            start_time = time.time()

            eq_ref_wav: Optional[np.ndarray] = None
            if eq_reference_wav_path and Path(eq_reference_wav_path).exists():
                try:
                    eq_ref_wav, _ = AudioPreprocessor.load_audio(
                        Path(eq_reference_wav_path), DEFAULT_SAMPLE_RATE
                    )
                except Exception:
                    eq_ref_wav = None

            job_sig = hashlib.sha1(
                f"{resolved_engine_name}::{profile.get('id')}::{speed}::{nfe_step}::{cfg_strength}::{raw_text[:512]}::{len(raw_text)}".encode(
                    "utf-8", errors="ignore"
                )
            ).hexdigest()[:12]
            prof_tag = f"p{profile.get('id')}" if profile.get("id") is not None else "anon"
            chunk_cache_dir = TEMP_DIR / f"synth_cache_{prof_tag}_{job_sig}"
            chunk_cache_dir.mkdir(parents=True, exist_ok=True)
            completed_all_cleanly = False

            try:
                for take_idx in range(takes_count):
                    if self._is_cancelled(cancel_event):
                        break

                    take_seed = random.randint(1000, 999999) if takes_count > 1 else None
                    ordered_chunks_wav: List[Optional[np.ndarray]] = [None] * len(chunks)
                    take_aborted = False

                    chunk_plan: List[Tuple[int, TextChunk, Dict, str, str]] = []
                    for i, chunk in enumerate(chunks):
                        active_prof = profile
                        if multi_speaker_mode and chunk.speaker_name and speaker_profiles_map:
                            sp_key = chunk.speaker_name.strip().lower()
                            for k_name, mapped_p in speaker_profiles_map.items():
                                if k_name.lower() == sp_key:
                                    active_prof = mapped_p
                                    break
                        custom_ckpt = (
                            active_prof.get("finetuned_ckpt_path", "") if use_finetuned_weights else ""
                        )
                        custom_vocab = (
                            active_prof.get("finetuned_vocab_path", "") if use_finetuned_weights else ""
                        )
                        chunk_plan.append((i, chunk, active_prof, str(custom_ckpt), str(custom_vocab)))

                    distinct_ckpts = {item[3] for item in chunk_plan}
                    if len(distinct_ckpts) > 1:
                        execution_order = sorted(chunk_plan, key=lambda x: (x[3], x[0]))
                    else:
                        execution_order = chunk_plan

                    for orig_idx, chunk, active_prof, custom_ckpt, custom_vocab in execution_order:
                        if self._is_cancelled(cancel_event):
                            take_aborted = True
                            break

                        engine.load(custom_ckpt=custom_ckpt, custom_vocab=custom_vocab)

                        ref_audio, raw_ref_text = self._resolve_emotion_ref(
                            active_prof, chunk.emotion_category
                        )
                        ref_cache_key = f"{ref_audio}::{raw_ref_text}::{do_accents}"
                        if ref_cache_key not in ref_text_cache:
                            has_cyrillic = bool(re.search(r"[А-Яа-яЁё]", raw_ref_text))
                            cleaned_ref = self.text_processor.clean_text(
                                raw_ref_text,
                                normalize_numbers=has_cyrillic,
                                lexicon_rules=(lexicon_rules if has_cyrillic else None),
                            )
                            if do_accents and has_cyrillic:
                                cleaned_ref = self.text_processor.accentizer.process(
                                    cleaned_ref, force=False
                                )
                            ref_text_cache[ref_cache_key] = cleaned_ref
                        ref_text = ref_text_cache[ref_cache_key]

                        chunk_text = chunk.text
                        elapsed = time.time() - start_time
                        eta_str = ""
                        if global_step > 0:
                            avg_per_step = elapsed / global_step
                            rem_sec = int(avg_per_step * (total_steps - global_step))
                            eta_str = f" | Осталось ~ {rem_sec // 60} мин {rem_sec % 60} сек"

                        take_prefix = f"[Дубль {take_idx + 1}/{takes_count}] " if takes_count > 1 else ""
                        speaker_prefix = f"[{active_prof['name']}] " if multi_speaker_mode else ""

                        if progress_callback:
                            preview = chunk_text[:48] + ("..." if len(chunk_text) > 48 else "")
                            progress_callback(
                                global_step,
                                total_steps,
                                f"{take_prefix}{speaker_prefix}Фрагмент {orig_idx + 1}/{len(chunks)}{eta_str}: «{preview}»",
                            )

                        cached_chunk_file = chunk_cache_dir / f"take{take_idx}_chunk{orig_idx:05d}.wav"
                        wav_chunk: Optional[np.ndarray] = None
                        sr = DEFAULT_SAMPLE_RATE

                        if takes_count == 1 and cached_chunk_file.exists():
                            try:
                                wav_chunk, sr = AudioPreprocessor.load_audio(
                                    cached_chunk_file, DEFAULT_SAMPLE_RATE
                                )
                            except Exception:
                                wav_chunk = None

                        if wav_chunk is None:
                            base_seed = (take_seed + orig_idx) if take_seed is not None else None
                            max_attempts = max(1, 1 + int(quality_retries))
                            for attempt in range(max_attempts):
                                cur_seed = (
                                    (base_seed + attempt * 10007)
                                    if base_seed is not None
                                    else (random.randint(1000, 999999) if attempt > 0 else None)
                                )
                                try:
                                    wav_chunk, sr = engine.synthesize_chunk(
                                        text=chunk_text,
                                        ref_audio_path=ref_audio,
                                        ref_text=ref_text,
                                        speed=speed,
                                        nfe_step=nfe_step,
                                        cfg_strength=cfg_strength,
                                        seed=cur_seed,
                                    )
                                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                                    err_low = str(exc).lower()
                                    if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in err_low or "cuda" in err_low:
                                        gc.collect()
                                        if torch.cuda.is_available():
                                            torch.cuda.empty_cache()
                                        fallback_nfe = max(16, min(int(nfe_step), 24))
                                        if progress_callback:
                                            progress_callback(
                                                global_step,
                                                total_steps,
                                                f"Внимание: нехватка VRAM на фрагменте {orig_idx + 1}: повтор с NFE={fallback_nfe}...",
                                            )
                                        wav_chunk, sr = engine.synthesize_chunk(
                                            text=chunk_text,
                                            ref_audio_path=ref_audio,
                                            ref_text=ref_text,
                                            speed=speed,
                                            nfe_step=fallback_nfe,
                                            cfg_strength=cfg_strength,
                                            seed=cur_seed,
                                        )
                                    else:
                                        raise

                                if self._is_chunk_audio_healthy(wav_chunk, sr, chunk_text):
                                    break

                        if sr != DEFAULT_SAMPLE_RATE:
                            wav_chunk = AudioPreprocessor.resample_audio(
                                wav_chunk, sr, DEFAULT_SAMPLE_RATE
                            )

                        prepared_chunk = LongAudioStitcher.prepare_chunk(
                            wav_chunk,
                            sr=DEFAULT_SAMPLE_RATE,
                            crossfade_ms=crossfade_ms,
                        )
                        if takes_count == 1:
                            try:
                                sf.write(
                                    str(cached_chunk_file),
                                    prepared_chunk,
                                    DEFAULT_SAMPLE_RATE,
                                    subtype="PCM_16",
                                )
                            except Exception:
                                pass

                        ordered_chunks_wav[orig_idx] = prepared_chunk
                        global_step += 1

                        if global_step % 6 == 0:
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    if take_aborted and take_idx >= 1:
                        break

                    generated_parts: List[Tuple[np.ndarray, bool, bool]] = []
                    for idx_c, wav_c in enumerate(ordered_chunks_wav):
                        if wav_c is not None:
                            generated_parts.append(
                                (
                                    wav_c,
                                    chunks[idx_c].is_paragraph_end,
                                    chunks[idx_c].is_clause_break,
                                )
                            )

                    if not generated_parts:
                        if take_aborted and not all_takes_paths:
                            raise InterruptedError("Генерация остановлена пользователем.")
                        break

                    final_wav = LongAudioStitcher.stitch_chunks(
                        generated_parts,
                        sr=DEFAULT_SAMPLE_RATE,
                        sentence_pause_ms=sentence_pause_ms,
                        paragraph_pause_ms=paragraph_pause_ms,
                        crossfade_ms=crossfade_ms,
                        already_prepared=True,
                    )
                    generated_parts.clear()

                    if eq_ref_wav is not None and len(eq_ref_wav) > 0:
                        final_wav = AudioMatcherAndExporter.match_eq_spectrum(
                            final_wav, eq_ref_wav, sr=DEFAULT_SAMPLE_RATE
                        )

                    if takes_count == 1 or take_idx == 0:
                        take_target_path = output_path
                    else:
                        take_target_path = (
                            output_path.parent
                            / f"{output_path.stem}_take{take_idx + 1}{output_path.suffix}"
                        )

                    saved_path, dur = AudioMatcherAndExporter.export_audio_file(
                        wav=final_wav,
                        current_sr=DEFAULT_SAMPLE_RATE,
                        output_path=take_target_path,
                        target_sr=export_sr,
                        channels=export_channels,
                        export_format=export_format,
                    )
                    all_takes_paths.append(saved_path)
                    if take_idx == 0:
                        primary_out_path = saved_path
                        primary_duration = dur

                    if take_aborted:
                        break

                completed_all_cleanly = not self._is_cancelled(cancel_event)
            finally:
                self._active_cancel_event = None
                if completed_all_cleanly and chunk_cache_dir.exists():
                    shutil.rmtree(chunk_cache_dir, ignore_errors=True)
                gc.collect()

            return primary_out_path, primary_duration, all_takes_paths
