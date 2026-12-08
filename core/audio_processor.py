import math
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import scipy.signal as signal
import sounddevice as sd
import soundfile as sf

from config import (
    CROSSFADE_MS,
    DEFAULT_EMOTION_CATEGORIES,
    DEFAULT_SAMPLE_RATE,
    PARAGRAPH_PAUSE_MS,
    SENTENCE_PAUSE_MS,
    TARGET_RMS,
)
from core.vocal_separator import VocalSeparator


class MicrophoneRecorder:
    _active_streams_count: int = 0
    _global_lock = threading.Lock()

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.recording = False
        self._frames: List[np.ndarray] = []
        self._stream: Optional[sd.InputStream] = None
        self._stream_sr: int = sample_rate
        self._lock = threading.Lock()
        self.level_callback: Optional[Callable[[float], None]] = None

    @staticmethod
    def _normalize_device_name(name: str) -> str:
        clean = name.strip()
        clean = re.sub(r"\s*\((?:channel|ch|канал)[^)]*\)", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\s*;\s*\d+\s*channels?.*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\s+", " ", clean)
        return clean.strip().lower()

    @classmethod
    def get_input_devices(cls, refresh: bool = False) -> List[Dict]:
        if refresh:
            with cls._global_lock:
                can_reinit = (cls._active_streams_count <= 0)
            if can_reinit:
                try:
                    sd._terminate()
                    sd._initialize()
                except Exception:
                    pass

        try:
            hostapis = sd.query_hostapis()
            all_devices = sd.query_devices()
        except Exception:
            return []

        default_input_name_norm = ""
        try:
            default_dev = sd.query_devices(kind="input")
            if default_dev and isinstance(default_dev, dict):
                default_input_name_norm = cls._normalize_device_name(default_dev.get("name", ""))
        except Exception:
            pass

        preferred_api_order = [
            "Windows WASAPI",
            "Windows DirectSound",
            "Core Audio",
            "PulseAudio",
            "PipeWire",
            "ALSA",
            "MME",
        ]

        chosen_api_indices: List[int] = []
        for pref_name in preferred_api_order:
            for api_idx, api_info in enumerate(hostapis):
                api_name = api_info.get("name", "")
                if pref_name.lower() in api_name.lower():
                    has_inputs = any(
                        all_devices[d_idx].get("max_input_channels", 0) > 0
                        for d_idx in api_info.get("devices", [])
                        if 0 <= d_idx < len(all_devices)
                    )
                    if has_inputs:
                        chosen_api_indices = [api_idx]
                        break
            if chosen_api_indices:
                break

        if not chosen_api_indices:
            chosen_api_indices = [
                idx for idx, api in enumerate(hostapis)
                if "wdm-ks" not in api.get("name", "").lower()
            ]

        ignored_substrings = (
            "microsoft sound mapper",
            "переназначение звуковых",
            "primary sound capture",
            "первичный драйвер записи",
            "stereo mix",
            "стерео микшер",
            "what u hear",
            "wave out mix",
            "loopback",
            "pc speaker",
        )

        result: List[Dict] = []
        seen_names: List[str] = []

        for api_idx in chosen_api_indices:
            device_indices = hostapis[api_idx].get("devices", [])
            for dev_idx in device_indices:
                if not (0 <= dev_idx < len(all_devices)):
                    continue
                dev = all_devices[dev_idx]
                if dev.get("max_input_channels", 0) <= 0:
                    continue

                raw_name = dev.get("name", "").strip()
                if not raw_name:
                    continue

                norm_name = cls._normalize_device_name(raw_name)
                if any(bad in norm_name for bad in ignored_substrings):
                    continue

                is_duplicate = False
                for existing in seen_names:
                    if norm_name == existing:
                        is_duplicate = True
                        break
                    min_len = min(len(norm_name), len(existing))
                    if min_len >= 26 and norm_name[:min_len] == existing[:min_len]:
                        is_duplicate = True
                        break

                if is_duplicate:
                    continue

                seen_names.append(norm_name)
                is_default = bool(
                    default_input_name_norm
                    and (
                        norm_name == default_input_name_norm
                        or norm_name[:26] == default_input_name_norm[:26]
                    )
                )

                result.append(
                    {
                        "index": int(dev_idx),
                        "name": raw_name,
                        "default_samplerate": int(round(dev.get("default_samplerate", DEFAULT_SAMPLE_RATE))),
                        "channels": int(dev.get("max_input_channels", 1)),
                        "is_default": is_default,
                    }
                )

        result.sort(key=lambda d: (not d["is_default"], d["name"].lower()))
        return result

    def _close_active_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            with self._global_lock:
                MicrophoneRecorder._active_streams_count = max(
                    0, MicrophoneRecorder._active_streams_count - 1
                )

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if not self.recording:
            return
        if indata.ndim > 1:
            chunk = np.mean(indata, axis=1, dtype=np.float32).copy()
        else:
            chunk = indata.astype(np.float32, copy=True)

        with self._lock:
            self._frames.append(chunk)

        cb = self.level_callback
        if cb is not None:
            try:
                rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
                level = min(1.0, rms * 6.0)
                cb(level)
            except Exception:
                pass

    def start(
        self,
        level_callback: Optional[Callable[[float], None]] = None,
        device_index: Optional[int] = None,
    ) -> None:
        self.recording = False
        self._close_active_stream()

        self.level_callback = level_callback
        with self._lock:
            self._frames = []

        target_sr = self.sample_rate
        max_ch = 2
        if device_index is not None:
            try:
                dev_info = sd.query_devices(device_index)
                native_sr = int(round(dev_info.get("default_samplerate", self.sample_rate)))
                if native_sr > 0:
                    target_sr = native_sr
                max_ch = max(1, min(2, int(dev_info.get("max_input_channels", 1))))
            except Exception:
                pass

        sr_candidates: List[int] = []
        for s in (target_sr, self.sample_rate, 48000, 44100, 16000):
            if s > 0 and s not in sr_candidates:
                sr_candidates.append(s)

        ch_candidates = [1, 2] if max_ch >= 2 else [1]
        last_err: Optional[Exception] = None

        for cand_sr in sr_candidates:
            for cand_ch in ch_candidates:
                try:
                    stream = sd.InputStream(
                        samplerate=cand_sr,
                        device=device_index,
                        channels=cand_ch,
                        dtype="float32",
                        callback=self._audio_callback,
                    )
                    self._stream_sr = cand_sr
                    self._stream = stream
                    self.recording = True
                    stream.start()
                    with self._global_lock:
                        MicrophoneRecorder._active_streams_count += 1
                    return
                except Exception as exc:
                    last_err = exc
                    continue

        self.recording = False
        raise RuntimeError(f"Не удалось открыть микрофон для записи: {last_err}")

    def stop(self, save_path: Path) -> Tuple[Path, float]:
        self.recording = False
        self._close_active_stream()

        with self._lock:
            if not self._frames:
                audio = np.zeros(int(self.sample_rate * 1.0), dtype=np.float32)
                self._stream_sr = self.sample_rate
            else:
                audio = np.concatenate(self._frames, axis=0)
            self._frames = []

        if self._stream_sr != self.sample_rate and len(audio) > 0:
            audio = AudioPreprocessor.resample_audio(audio, self._stream_sr, self.sample_rate)

        cleaned = AudioPreprocessor.clean_and_normalize(audio, self.sample_rate)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(save_path), cleaned, self.sample_rate, subtype="PCM_16")
        duration = len(cleaned) / float(self.sample_rate)
        return save_path, duration


class AudioPreprocessor:
    _separator = VocalSeparator()

    @staticmethod
    def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr or len(wav) == 0:
            return wav.astype(np.float32, copy=False)
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        resampled = signal.resample_poly(wav, up, down, axis=0)
        return np.asarray(resampled, dtype=np.float32)

    @staticmethod
    def _decode_with_pyav(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
        import av

        with av.open(str(path)) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                raise ValueError("В файле не найдена аудиодорожка.")

            resampler = av.AudioResampler(format="fltp", layout="mono", rate=int(target_sr))
            chunks: List[np.ndarray] = []

            def _collect(resampled_out) -> None:
                if resampled_out is None:
                    return
                frames = resampled_out if isinstance(resampled_out, list) else [resampled_out]
                for rf in frames:
                    arr = rf.to_ndarray()
                    if arr.size > 0:
                        chunks.append(arr.reshape(-1).astype(np.float32, copy=False))

            for frame in container.decode(audio_stream):
                _collect(resampler.resample(frame))
            try:
                _collect(resampler.resample(None))
            except Exception:
                pass

            if not chunks:
                raise ValueError("Декодер PyAV вернул пустой аудиопоток.")
            return np.concatenate(chunks, axis=0), int(target_sr)

    @staticmethod
    def _decode_with_ffmpeg(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
        import shutil
        import subprocess

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = None
        if not ffmpeg_bin:
            raise FileNotFoundError("Исполняемый файл ffmpeg не найден.")

        cmd = [
            ffmpeg_bin,
            "-v", "error",
            "-i", str(path),
            "-vn",
            "-ac", "1",
            "-ar", str(int(target_sr)),
            "-f", "f32le",
            "pipe:1",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            creationflags=creationflags,
        )
        if proc.returncode != 0 or not proc.stdout:
            err_txt = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg не смог декодировать файл: {err_txt or 'пустой вывод'}")

        mono = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if mono.size == 0:
            raise ValueError("ffmpeg вернул пустой аудиопоток.")
        return mono, int(target_sr)

    @staticmethod
    def load_audio(path: Path, target_sr: int = DEFAULT_SAMPLE_RATE) -> Tuple[np.ndarray, int]:
        path = Path(path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Аудиофайл не найден или недоступен: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Аудиофайл пуст (0 байт): {path}")

        errors: List[str] = []

        # 1. Быстрый путь через soundfile (WAV, FLAC, OGG, стандартный MP3)
        try:
            wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = np.mean(wav, axis=1, dtype=np.float32)
            if sr != target_sr:
                mono = AudioPreprocessor.resample_audio(mono, sr, target_sr)
                sr = target_sr
            return mono, sr
        except Exception as exc:
            errors.append(f"soundfile: {exc}")

        # 2. Универсальный декодер PyAV (поддерживает M4A/AAC, MP4, WebM/Opus и нестандартные MP3)
        try:
            return AudioPreprocessor._decode_with_pyav(path, target_sr)
        except Exception as exc:
            errors.append(f"PyAV: {exc}")

        # 3. Запасной декодер через ffmpeg CLI
        try:
            return AudioPreprocessor._decode_with_ffmpeg(path, target_sr)
        except Exception as exc:
            errors.append(f"ffmpeg: {exc}")

        # 4. Последняя попытка через torchaudio
        try:
            import torchaudio
            import torch

            tensor, sr = torchaudio.load(str(path))
            mono = (
                torch.mean(tensor, dim=0).cpu().numpy().astype(np.float32)
                if tensor.ndim > 1
                else tensor.cpu().numpy().astype(np.float32)
            )
            if sr != target_sr:
                mono = AudioPreprocessor.resample_audio(mono, sr, target_sr)
                sr = target_sr
            return mono, sr
        except Exception as exc:
            errors.append(f"torchaudio: {exc}")

        raise RuntimeError(
            f"Не удалось декодировать аудиофайл '{path.name}'. "
            f"Возможно, файл повреждён или имеет неподдерживаемый кодек. "
            f"Детали: {' | '.join(errors)}"
        )

    @staticmethod
    def _compute_active_speech_rms(
        wav: np.ndarray,
        sr: int,
        threshold_db: float = -46.0,
    ) -> float:
        frame_len = max(64, int(sr * 0.02))
        if len(wav) < frame_len * 2:
            return float(np.sqrt(np.mean(np.square(wav)) + 1e-12))

        thresh = 10.0 ** (threshold_db / 20.0)
        n_frames = len(wav) // frame_len
        frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        energies = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        active = energies[energies > thresh]
        if len(active) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(active)) + 1e-12))

    @classmethod
    def measure_raw_clipping(
        cls,
        input_paths: List[Path],
        clip_threshold: float = 0.99,
    ) -> Tuple[int, float]:
        """Оценивает клиппинг (|x| >= 0.99) в исходных файлах до лимитера clean_and_normalize."""
        total_clipped = 0
        total_samples = 0
        for p in input_paths:
            if not p or not p.exists():
                continue
            try:
                wav, _ = cls.load_audio(p, DEFAULT_SAMPLE_RATE)
                if len(wav) == 0:
                    continue
                total_clipped += int(np.sum(np.abs(wav) >= clip_threshold))
                total_samples += int(len(wav))
            except Exception:
                continue
        ratio = float(total_clipped / total_samples) if total_samples > 0 else 0.0
        return total_clipped, ratio

    @staticmethod
    def analyze_reference_quality(
        wav: np.ndarray,
        sr: int = DEFAULT_SAMPLE_RATE,
        raw_clipping_samples: Optional[int] = None,
        raw_clipping_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Оценивает качество эталонного аудио:
        - SNR (отношение сигнал/шум, дБ)
        - Клиппинг (доля и количество сэмплов >= 0.99)
        - Чистая длительность активной речи (сек)
        Возвращает словарь со статусом (Отлично / Средне / Шумно/Клиппинг) и метриками.
        """
        if wav is None or sr <= 0:
            return {
                "status": "bad",
                "status_label": "Шумно/Клиппинг",
                "snr_db": 0.0,
                "clipping_samples": 0,
                "clipping_ratio": 0.0,
                "clipping_pct": 0.0,
                "speech_duration_sec": 0.0,
                "total_duration_sec": 0.0,
                "issues": ["Пустое аудио"],
                "recommendation": "Запишите или выберите корректный аудиофайл с речью.",
                "summary": "Пустое аудио",
            }

        arr = np.asarray(wav, dtype=np.float32)
        if arr.size == 0:
            return {
                "status": "bad",
                "status_label": "Шумно/Клиппинг",
                "snr_db": 0.0,
                "clipping_samples": 0,
                "clipping_ratio": 0.0,
                "clipping_pct": 0.0,
                "speech_duration_sec": 0.0,
                "total_duration_sec": 0.0,
                "issues": ["Пустое аудио"],
                "recommendation": "Запишите или выберите корректный аудиофайл с речью.",
                "summary": "Пустое аудио",
            }

        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        if arr.ndim > 1:
            if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 8:
                arr = arr.T
            peak_abs = np.max(np.abs(arr), axis=1)
            mono = np.mean(arr, axis=1, dtype=np.float32)
        else:
            peak_abs = np.abs(arr)
            mono = arr

        total_samples = len(mono)
        total_duration_sec = float(total_samples / float(sr))

        # 1. Расчёт клиппинга (сэмплы >= 0.99) + учёт клиппинга до нормализации, если передан
        clipped_samples = int(np.sum(peak_abs >= 0.99))
        clipping_ratio = float(clipped_samples / max(1, total_samples))
        if raw_clipping_ratio is not None and raw_clipping_ratio > clipping_ratio:
            clipping_ratio = float(raw_clipping_ratio)
            if raw_clipping_samples is not None:
                clipped_samples = max(clipped_samples, int(raw_clipping_samples))
        clipping_pct = clipping_ratio * 100.0

        # 2. Фреймовый VAD-анализ (окно 20 мс) для расчёта SNR и чистой длительности речи
        frame_len = max(32, int(sr * 0.02))
        n_frames = total_samples // frame_len
        if n_frames < 2:
            rms_all = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
            speech_duration_sec = total_duration_sec if rms_all > 0.004 else 0.0
            snr_db = 0.0
        else:
            frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
            energies = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)

            zero_mask = energies <= 1e-6
            non_zero = energies[~zero_mask]
            if len(non_zero) == 0:
                speech_duration_sec = 0.0
                snr_db = 0.0
            else:
                peak_rms = float(np.percentile(non_zero, 95))
                abs_floor = 10.0 ** (-48.0 / 20.0)
                zero_ratio = float(np.mean(zero_mask))
                quiet_non_zero = non_zero[non_zero < max(abs_floor * 2.0, peak_rms * 0.15)]

                if zero_ratio >= 0.12 and len(quiet_non_zero) < max(3, int(len(non_zero) * 0.05)):
                    # Студийная запись с цифровым гейтом пауз (нулевые паузы без фонового шума)
                    speech_thresh = max(abs_floor, peak_rms * 0.10)
                    speech_mask = energies > speech_thresh
                    speech_duration_sec = float(np.sum(speech_mask) * frame_len / float(sr))
                    signal_energies = energies[speech_mask]
                    if len(signal_energies) == 0:
                        snr_db = 0.0
                    else:
                        signal_rms = float(np.sqrt(np.mean(np.square(signal_energies)) + 1e-12))
                        snr_db = float(
                            np.clip(20.0 * np.log10((signal_rms + 1e-9) / (1e-4 + 1e-9)), -10.0, 60.0)
                        )
                else:
                    noise_p10 = float(np.percentile(non_zero, 10))
                    speech_thresh = max(
                        min(abs_floor, peak_rms * 0.25),
                        min(noise_p10 * 2.2, peak_rms * 0.35),
                    )
                    speech_mask = energies > speech_thresh
                    speech_duration_sec = float(np.sum(speech_mask) * frame_len / float(sr))

                    signal_energies = energies[speech_mask]
                    if len(signal_energies) == 0:
                        snr_db = 0.0
                    else:
                        signal_rms = float(np.sqrt(np.mean(np.square(signal_energies)) + 1e-12))
                        noise_candidates = non_zero[non_zero <= speech_thresh]
                        if len(noise_candidates) >= max(3, int(len(non_zero) * 0.05)):
                            noise_rms = float(np.median(noise_candidates))
                        else:
                            noise_rms = noise_p10
                        snr_db = float(20.0 * np.log10((signal_rms + 1e-9) / (noise_rms + 1e-9)))
                        snr_db = float(np.clip(snr_db, -10.0, 60.0))

        # 3. Итоговый вердикт и рекомендации
        issues: List[str] = []
        recommendations: List[str] = []
        is_bad = False
        is_medium = False

        if clipping_pct >= 0.3 or (clipped_samples >= 80 and clipping_pct >= 0.1):
            is_bad = True
            issues.append(f"сильный клиппинг ({clipping_pct:.2f}%)")
            recommendations.append("уменьшите усиление микрофона или выберите запись без перегруза")
        elif clipping_pct >= 0.02 or clipped_samples >= 10:
            is_medium = True
            issues.append(f"лёгкий клиппинг ({clipping_pct:.2f}%)")
            recommendations.append("проверьте пики громкости — возможны лёгкие искажения")

        if snr_db < 14.0:
            is_bad = True
            issues.append(f"высокий шум (SNR {snr_db:.1f} дБ)")
            recommendations.append("включите «ИИ-очистку от музыки/шума» в Про-настройках")
        elif snr_db < 22.0:
            is_medium = True
            issues.append(f"заметный фон (SNR {snr_db:.1f} дБ)")
            recommendations.append("для более чистого клона можно включить ИИ-очистку звука")

        if speech_duration_sec < 2.0:
            is_bad = True
            issues.append(f"слишком мало речи ({speech_duration_sec:.1f} сек)")
            recommendations.append("загрузите фрагмент с 5–12 сек чистой речи")
        elif speech_duration_sec < 4.0:
            is_medium = True
            issues.append(f"короткая речь ({speech_duration_sec:.1f} сек)")
            recommendations.append("оптимальная длина чистой речи — 5–12 сек")

        if is_bad:
            status = "bad"
            status_label = "Шумно/Клиппинг"
        elif is_medium:
            status = "medium"
            status_label = "Средне"
        else:
            status = "good"
            status_label = "Отлично"

        summary = (
            f"SNR: {snr_db:.1f} дБ  •  "
            f"Клиппинг: {clipping_pct:.2f}% ({clipped_samples} сэмпл.)  •  "
            f"Чистая речь: {speech_duration_sec:.1f} с / {total_duration_sec:.1f} с"
        )
        recommendation = (
            "; ".join(recommendations).capitalize() + "."
            if recommendations
            else "Эталон чистый и хорошо подходит для клонирования голоса."
        )

        return {
            "status": status,
            "status_label": status_label,
            "snr_db": round(snr_db, 1),
            "clipping_samples": clipped_samples,
            "clipping_ratio": clipping_ratio,
            "clipping_pct": round(clipping_pct, 3),
            "speech_duration_sec": round(speech_duration_sec, 2),
            "total_duration_sec": round(total_duration_sec, 2),
            "issues": issues,
            "recommendation": recommendation,
            "summary": summary,
        }

    @classmethod
    def clean_and_normalize(
        cls,
        wav: np.ndarray,
        sr: int = DEFAULT_SAMPLE_RATE,
        trim_silence: bool = True,
        isolate_vocals: bool = False,
    ) -> np.ndarray:
        if len(wav) == 0:
            return wav
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1, dtype=np.float32)

        wav = wav - float(np.mean(wav))

        if isolate_vocals:
            wav = cls._separator.isolate_vocals(wav, sr)

        if sr > 160:
            sos = signal.butter(4, 70.0, btype="highpass", fs=sr, output="sos")
            wav = signal.sosfilt(sos, wav).astype(np.float32)

        if trim_silence:
            wav = cls.trim_edges(wav, sr, threshold_db=-48.0, pad_ms=260)

        active_rms = cls._compute_active_speech_rms(wav, sr, threshold_db=-47.0)
        if active_rms > 0.0018:
            gain = min(12.0, TARGET_RMS / active_rms)
            wav = wav * gain
        peak = float(np.max(np.abs(wav)) + 1e-9)
        if peak > 0.95:
            wav = wav * (0.95 / peak)
        return wav.astype(np.float32)

    @classmethod
    def unload_separator(cls) -> None:
        cls._separator.unload()

    @staticmethod
    def trim_edges(wav: np.ndarray, sr: int, threshold_db: float = -48.0, pad_ms: int = 260) -> np.ndarray:
        frame_len = max(32, int(sr * 0.02))
        if len(wav) < frame_len * 2:
            return wav
        threshold = 10.0 ** (threshold_db / 20.0)
        num_frames = len(wav) // frame_len
        frames = wav[: num_frames * frame_len].reshape(num_frames, frame_len)
        energies = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        active = np.where(energies > threshold)[0]
        if len(active) == 0:
            return wav
        pad_samples = int(sr * (pad_ms / 1000.0))
        start = max(0, int(active[0]) * frame_len - pad_samples)
        end = min(len(wav), (int(active[-1]) + 1) * frame_len + pad_samples)
        return wav[start:end]

    @staticmethod
    def compute_waveform_peaks(file_path: Path, num_bins: int = 400) -> Tuple[np.ndarray, float]:
        if not file_path or not file_path.exists():
            return np.zeros(num_bins, dtype=np.float32), 0.0
        try:
            wav, sr = AudioPreprocessor.load_audio(file_path, DEFAULT_SAMPLE_RATE)
            dur = len(wav) / float(sr)
            if len(wav) == 0:
                return np.zeros(num_bins, dtype=np.float32), 0.0
            if len(wav) < num_bins:
                padded = np.zeros(num_bins, dtype=np.float32)
                padded[: len(wav)] = np.abs(wav)
                return padded, dur
            step = len(wav) // num_bins
            trimmed = np.abs(wav[: step * num_bins]).reshape(num_bins, step)
            peaks = np.max(trimmed, axis=1).astype(np.float32)
            max_p = float(np.max(peaks) + 1e-9)
            if max_p > 0:
                peaks = peaks / max_p
            return peaks, dur
        except Exception:
            return np.zeros(num_bins, dtype=np.float32), 0.0

    @classmethod
    def crop_audio_file_region(
        cls,
        file_path: Path,
        start_ratio: float,
        end_ratio: float,
        output_path: Optional[Path] = None,
    ) -> Tuple[Path, float]:
        file_path = Path(file_path)
        try:
            wav, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
            was_multichannel = (wav.shape[1] > 1)
            audio_data = wav if was_multichannel else wav[:, 0]
        except Exception:
            audio_data, sr = cls.load_audio(file_path, DEFAULT_SAMPLE_RATE)
            was_multichannel = False

        n = len(audio_data)
        if n == 0:
            return output_path or file_path, 0.0

        start_ratio = float(np.clip(start_ratio, 0.0, 0.99))
        end_ratio = float(np.clip(end_ratio, start_ratio + 0.01, 1.0))

        s_idx = max(0, min(n - 1, int(round(start_ratio * n))))
        min_len = min(n - s_idx, max(1, int(0.15 * sr)))
        e_idx = max(s_idx + min_len, min(n, int(round(end_ratio * n))))
        cropped = audio_data[s_idx:e_idx].copy()

        fade_len = min(int(sr * 0.020), len(cropped) // 6)
        if fade_len > 4:
            ramp_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            ramp_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            if was_multichannel:
                cropped[:fade_len, :] *= ramp_in[:, None]
                cropped[-fade_len:, :] *= ramp_out[:, None]
            else:
                cropped[:fade_len] *= ramp_in
                cropped[-fade_len:] *= ramp_out

        target = Path(output_path) if output_path is not None else file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.parent / f".crop_tmp_{uuid.uuid4().hex[:8]}{target.suffix or '.wav'}"

        try:
            sf.write(str(tmp_target), cropped, sr, subtype="PCM_16")
            os.replace(str(tmp_target), str(target))
        finally:
            if tmp_target.exists():
                tmp_target.unlink(missing_ok=True)

        return target, len(cropped) / float(sr)

    @staticmethod
    def estimate_emotion_category(file_path: Path) -> str:
        try:
            info = sf.info(str(file_path))
            max_frames = int(min(info.frames, info.samplerate * 15.0))
            if max_frames < int(0.25 * info.samplerate):
                return DEFAULT_EMOTION_CATEGORIES[0]

            wav, sr = sf.read(str(file_path), frames=max_frames, dtype="float32", always_2d=True)
            mono = np.mean(wav, axis=1, dtype=np.float32)
            if len(mono) < int(0.25 * sr):
                return DEFAULT_EMOTION_CATEGORIES[0]

            raw_rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-9))
            peak = float(np.max(np.abs(mono)) + 1e-9)
            norm_mono = mono / peak if peak > 1e-4 else mono
            norm_rms = float(np.sqrt(np.mean(np.square(norm_mono)) + 1e-9))
            zcr = float(np.mean(np.abs(np.diff(np.sign(norm_mono)))) / 2.0)

            if (raw_rms > 0.22 or norm_rms > 0.26) and zcr > 0.13:
                return "Бой / Крик (Combat)"
            if raw_rms < 0.038 and zcr > 0.12:
                return "Шёпот (Whisper)"
            if (raw_rms > 0.15 or norm_rms > 0.21) and zcr > 0.115:
                return "Злость (Angry)"
            return DEFAULT_EMOTION_CATEGORIES[0]
        except Exception:
            return DEFAULT_EMOTION_CATEGORIES[0]

    @staticmethod
    def _apply_micro_fade(wav: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE, fade_ms: int = 25) -> np.ndarray:
        fade_len = min(int(sr * (fade_ms / 1000.0)), len(wav) // 6)
        if fade_len > 4:
            wav = wav.copy()
            wav[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            wav[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return wav

    @staticmethod
    def _score_clip_quality(wav: np.ndarray, sr: int) -> float:
        dur = len(wav) / float(sr)
        if dur < 1.5:
            return 0.0
        rms = float(np.sqrt(np.mean(np.square(wav)) + 1e-9))
        if 6.0 <= dur <= 12.0:
            dur_bonus = 1.35
        elif 4.0 <= dur < 6.0 or 12.0 < dur <= 14.0:
            dur_bonus = 1.15
        else:
            dur_bonus = 0.85

        edge_len = min(int(0.12 * sr), len(wav) // 6)
        if edge_len > 10:
            tail_rms = float(np.sqrt(np.mean(np.square(wav[-edge_len:])) + 1e-9))
            edge_penalty = 0.75 if tail_rms > rms * 0.65 else 1.0
        else:
            edge_penalty = 1.0

        return rms * dur_bonus * edge_penalty

    @classmethod
    def process_multiple_reference_files(
        cls,
        input_paths: List[Path],
        ref_output_path: Path,
        full_output_path: Path,
        clips_output_dir: Optional[Path] = None,
        keep_full_audio: bool = False,
        isolate_vocals: bool = False,
        target_sr: int = DEFAULT_SAMPLE_RATE,
    ) -> Tuple[Path, Path, List[Path], float, float]:
        if not input_paths:
            raise ValueError("Список аудиофайлов пуст.")

        cleaned_clips: List[np.ndarray] = []
        saved_clip_paths: List[Path] = []

        if clips_output_dir is not None:
            clips_output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for idx, p in enumerate(input_paths):
                if not p.exists():
                    continue
                wav, sr = cls.load_audio(p, target_sr)
                wav = cls.clean_and_normalize(wav, sr, isolate_vocals=isolate_vocals)
                if len(wav) < int(0.4 * sr):
                    continue
                wav = cls._apply_micro_fade(wav, sr, fade_ms=25)
                cleaned_clips.append(wav)

                if clips_output_dir is not None:
                    clip_file = clips_output_dir / f"source_{idx + 1:03d}.wav"
                    sf.write(str(clip_file), wav, target_sr, subtype="PCM_16")
                    saved_clip_paths.append(clip_file)

                    txt_src = p.with_suffix(".txt")
                    if txt_src.exists():
                        try:
                            txt_content = txt_src.read_text(encoding="utf-8", errors="ignore").strip()
                            if txt_content:
                                clip_file.with_suffix(".txt").write_text(txt_content, encoding="utf-8")
                        except Exception:
                            pass
        finally:
            if isolate_vocals:
                cls.unload_separator()

        if not cleaned_clips:
            raise ValueError("Не удалось извлечь звук из выбранных файлов. Проверьте формат аудио.")

        pause_samples = int(target_sr * 0.28)
        pause_arr = np.zeros(pause_samples, dtype=np.float32)

        full_parts: List[np.ndarray] = []
        for i, cl in enumerate(cleaned_clips):
            full_parts.append(cl)
            if i < len(cleaned_clips) - 1:
                full_parts.append(pause_arr)

        full_wav = np.concatenate(full_parts, axis=0) if len(full_parts) > 1 else cleaned_clips[0]
        full_output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(full_output_path), full_wav, target_sr, subtype="PCM_16")
        full_dur = len(full_wav) / float(target_sr)

        max_ref_sec = 45.0 if keep_full_audio else 13.5

        if full_dur <= max_ref_sec:
            ref_wav = full_wav
        elif len(cleaned_clips) == 1:
            sub_segs = cls.split_by_silence(
                cleaned_clips[0], target_sr, min_len_s=5.5, max_len_s=max_ref_sec
            )
            scored = sorted(sub_segs, key=lambda s: cls._score_clip_quality(s, target_sr), reverse=True)
            ref_wav = scored[0] if scored else cleaned_clips[0][: int(max_ref_sec * target_sr)]
        else:
            all_candidate_segs: List[np.ndarray] = []
            for cl in cleaned_clips:
                if len(cl) <= int(max_ref_sec * target_sr):
                    all_candidate_segs.append(cl)
                else:
                    all_candidate_segs.extend(
                        cls.split_by_silence(cl, target_sr, min_len_s=4.5, max_len_s=11.5)
                    )

            indexed_candidates = list(enumerate(all_candidate_segs))
            indexed_candidates.sort(key=lambda item: cls._score_clip_quality(item[1], target_sr), reverse=True)

            chosen_indices: List[int] = []
            accum_samples = 0
            limit_samples = int(max_ref_sec * target_sr)

            for orig_i, seg in indexed_candidates:
                extra = len(seg) + (pause_samples if chosen_indices else 0)
                if accum_samples + extra <= limit_samples:
                    chosen_indices.append(orig_i)
                    accum_samples += extra
                if accum_samples >= int((max_ref_sec - 2.5) * target_sr):
                    break

            if not chosen_indices:
                first_seg = indexed_candidates[0][1]
                ref_wav = first_seg[:limit_samples]
            else:
                chosen_indices.sort()
                ref_parts: List[np.ndarray] = []
                for pos, c_idx in enumerate(chosen_indices):
                    ref_parts.append(all_candidate_segs[c_idx])
                    if pos < len(chosen_indices) - 1:
                        ref_parts.append(pause_arr)
                ref_wav = np.concatenate(ref_parts, axis=0)

        ref_wav = cls.clean_and_normalize(ref_wav, target_sr, trim_silence=False)
        ref_output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ref_output_path), ref_wav, target_sr, subtype="PCM_16")
        ref_dur = len(ref_wav) / float(target_sr)

        return ref_output_path, full_output_path, saved_clip_paths, ref_dur, full_dur

    @staticmethod
    def extract_best_reference_segment(
        input_path: Path,
        output_path: Path,
        min_sec: float = 5.0,
        max_sec: float = 60.0,
        isolate_vocals: bool = False,
        target_sr: int = DEFAULT_SAMPLE_RATE,
    ) -> Tuple[Path, float]:
        try:
            wav, sr = AudioPreprocessor.load_audio(input_path, target_sr)
            wav = AudioPreprocessor.clean_and_normalize(wav, sr, isolate_vocals=isolate_vocals)
            total_sec = len(wav) / float(sr)

            if total_sec <= max_sec:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(output_path), wav, sr, subtype="PCM_16")
                return output_path, total_sec

            segments = AudioPreprocessor.split_by_silence(wav, sr, min_len_s=min_sec, max_len_s=max_sec)
            best_seg = wav[: int(max_sec * sr)]
            best_score = -1.0

            for seg in segments:
                dur = len(seg) / float(sr)
                if dur < min_sec * 0.6:
                    continue
                score = AudioPreprocessor._score_clip_quality(seg, sr)
                if score > best_score:
                    best_score = score
                    best_seg = seg

            best_seg = AudioPreprocessor.clean_and_normalize(best_seg, sr, trim_silence=False)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_path), best_seg, sr, subtype="PCM_16")
            return output_path, len(best_seg) / float(sr)
        finally:
            if isolate_vocals:
                AudioPreprocessor.unload_separator()

    @staticmethod
    def split_by_silence(
        wav: np.ndarray,
        sr: int = DEFAULT_SAMPLE_RATE,
        min_len_s: float = 3.5,
        max_len_s: float = 10.5,
        silence_thresh_db: float = -45.0,
        min_silence_ms: int = 340,
    ) -> List[np.ndarray]:
        min_len_s = max(0.5, float(min_len_s))
        max_len_s = max(min_len_s + 0.8, float(max_len_s))

        hop = max(16, int(sr * 0.02))
        if len(wav) <= int(max_len_s * sr):
            return [wav] if len(wav) > int(0.8 * sr) else []

        thresh = 10.0 ** (silence_thresh_db / 20.0)
        min_silence_frames = max(1, int((min_silence_ms / 1000.0) / 0.02))
        min_frames = max(4, int(min_len_s / 0.02))
        max_frames = max(min_frames + 8, int(max_len_s / 0.02))
        lookback_frames = max(12, int(3.0 / 0.02))

        n_frames = len(wav) // hop
        if n_frames <= min_frames:
            return [wav]

        framed = wav[: n_frames * hop].reshape(n_frames, hop)
        rms_per_frame = np.sqrt(np.mean(np.square(framed), axis=1) + 1e-12)
        is_silent = rms_per_frame < thresh

        chunks: List[np.ndarray] = []
        start_f = 0
        cur_f = 0

        while cur_f < n_frames:
            seg_len = cur_f - start_f
            if seg_len >= min_frames:
                win_end = min(n_frames, cur_f + min_silence_frames)
                if win_end > cur_f and np.all(is_silent[cur_f:win_end]):
                    sil_end = win_end
                    while sil_end < n_frames and is_silent[sil_end] and (sil_end - cur_f) < int(1.2 / 0.02):
                        sil_end += 1
                    split_f = cur_f + max(min_silence_frames // 2, (sil_end - cur_f) // 2)
                elif seg_len >= max_frames:
                    search_start = max(start_f + min_frames, cur_f - lookback_frames)
                    if search_start > cur_f:
                        search_start = start_f + max(1, seg_len // 2)
                    slice_rms = rms_per_frame[search_start : cur_f + 1]
                    if len(slice_rms) >= 4:
                        window_rms = np.convolve(
                            slice_rms,
                            np.ones(4, dtype=np.float32) / 4.0,
                            mode="valid",
                        )
                        quietest_offset = int(np.argmin(window_rms)) if len(window_rms) > 0 else 0
                    elif len(slice_rms) > 0:
                        quietest_offset = int(np.argmin(slice_rms))
                    else:
                        quietest_offset = 0
                    split_f = search_start + quietest_offset
                else:
                    cur_f += 1
                    continue

                if split_f <= start_f:
                    split_f = min(n_frames, start_f + max(1, min_frames))

                clip = wav[start_f * hop : min(len(wav), split_f * hop)]
                clip = AudioPreprocessor.trim_edges(clip, sr, threshold_db=-50.0, pad_ms=260)
                clip = AudioPreprocessor._apply_micro_fade(clip, sr, fade_ms=20)
                if len(clip) >= int(1.0 * sr):
                    chunks.append(clip)
                start_f = split_f
                cur_f = start_f
                continue
            cur_f += 1

        if n_frames - start_f >= int(1.0 / 0.02):
            tail = wav[start_f * hop :]
            tail = AudioPreprocessor.trim_edges(tail, sr, threshold_db=-50.0, pad_ms=260)
            tail = AudioPreprocessor._apply_micro_fade(tail, sr, fade_ms=20)
            if len(tail) >= int(1.0 * sr):
                chunks.append(tail)

        return chunks if chunks else [wav]

    @classmethod
    def group_short_clips(
        cls,
        clips: List[np.ndarray],
        sr: int = DEFAULT_SAMPLE_RATE,
        short_thresh_s: float = 3.5,
        target_min_s: float = 4.5,
        target_max_s: float = 9.2,
        pause_ms: int = 260,
    ) -> List[np.ndarray]:
        if not clips:
            return []

        pause_arr = np.zeros(int(sr * (pause_ms / 1000.0)), dtype=np.float32)
        short_thresh_samples = int(short_thresh_s * sr)
        target_min_samples = int(target_min_s * sr)
        target_max_samples = int(target_max_s * sr)

        result: List[np.ndarray] = []
        buf: List[np.ndarray] = []
        buf_samples = 0

        def _flush_buf() -> None:
            nonlocal buf, buf_samples
            if not buf:
                return
            if len(buf) == 1:
                combined = buf[0]
            else:
                parts: List[np.ndarray] = []
                for idx, item in enumerate(buf):
                    parts.append(cls._apply_micro_fade(item, sr, fade_ms=20))
                    if idx < len(buf) - 1:
                        parts.append(pause_arr)
                combined = np.concatenate(parts, axis=0)
            combined = cls.clean_and_normalize(combined, sr, trim_silence=False)
            if len(combined) >= int(1.2 * sr):
                result.append(combined)
            buf = []
            buf_samples = 0

        for clip in clips:
            c_len = len(clip)
            if c_len < int(0.45 * sr):
                continue

            if c_len >= short_thresh_samples and not buf:
                result.append(clip)
                continue

            extra = c_len + (len(pause_arr) if buf else 0)
            if buf and (buf_samples + extra > target_max_samples):
                _flush_buf()

            buf.append(clip)
            buf_samples += c_len + (len(pause_arr) if len(buf) > 1 else 0)

            if buf_samples >= target_min_samples:
                _flush_buf()

        if buf:
            if result and (len(result[-1]) + len(pause_arr) + buf_samples <= int(10.2 * sr)):
                prev = result.pop()
                buf.insert(0, prev)
            _flush_buf()

        return result


class LongAudioStitcher:
    @staticmethod
    def prepare_chunk(
        chunk: np.ndarray,
        sr: int = DEFAULT_SAMPLE_RATE,
        crossfade_ms: int = CROSSFADE_MS,
    ) -> np.ndarray:
        if chunk is None or len(chunk) == 0:
            return np.zeros(0, dtype=np.float32)
        cleaned = AudioPreprocessor.clean_and_normalize(chunk, sr, trim_silence=True)
        if len(cleaned) == 0:
            return np.zeros(0, dtype=np.float32)

        fade_samples = int(sr * (crossfade_ms / 1000.0))
        edge = min(fade_samples, len(cleaned) // 8)
        if edge > 4:
            fade_in = np.linspace(0.0, 1.0, edge, dtype=np.float32)
            fade_out = np.linspace(1.0, 0.0, edge, dtype=np.float32)
            cleaned[:edge] *= fade_in
            cleaned[-edge:] *= fade_out
        return cleaned

    @staticmethod
    def stitch_chunks(
        audio_chunks: List[Union[Tuple[np.ndarray, bool], Tuple[np.ndarray, bool, bool]]],
        sr: int = DEFAULT_SAMPLE_RATE,
        sentence_pause_ms: int = SENTENCE_PAUSE_MS,
        paragraph_pause_ms: int = PARAGRAPH_PAUSE_MS,
        crossfade_ms: int = CROSSFADE_MS,
        already_prepared: bool = False,
    ) -> np.ndarray:
        if not audio_chunks:
            return np.zeros(sr, dtype=np.float32)

        processed_items: List[Tuple[np.ndarray, int]] = []
        num_items = len(audio_chunks)

        for idx, item in enumerate(audio_chunks):
            chunk = item[0]
            is_para_end = bool(item[1])
            is_clause_break = bool(item[2]) if len(item) > 2 else False

            cleaned = chunk if already_prepared else LongAudioStitcher.prepare_chunk(chunk, sr, crossfade_ms)
            if len(cleaned) == 0:
                continue

            pause_samples = 0
            if idx < num_items - 1:
                if is_para_end:
                    pause_ms = paragraph_pause_ms
                elif is_clause_break:
                    pause_ms = int(sentence_pause_ms * 0.55)
                else:
                    pause_ms = sentence_pause_ms
                pause_samples = max(0, int(sr * (pause_ms / 1000.0)))

            processed_items.append((cleaned, pause_samples))

        if not processed_items:
            return np.zeros(sr, dtype=np.float32)

        crossfade_samples = max(0, int(sr * (crossfade_ms / 1000.0)))
        total_samples = sum(len(c) + p for c, p in processed_items)
        final_wav = np.zeros(total_samples, dtype=np.float32)

        cursor = 0
        prev_len = 0
        prev_pause = -1

        for cleaned, pause_samples in processed_items:
            n = len(cleaned)
            if cursor > 0 and prev_pause == 0 and crossfade_samples > 8:
                ov = min(crossfade_samples, prev_len // 6, n // 6, cursor)
                if ov > 4:
                    cursor -= ov
            final_wav[cursor : cursor + n] += cleaned
            cursor += n + pause_samples
            prev_len = n
            prev_pause = pause_samples

        return final_wav[: max(1, cursor)]