import gc
import math
import shutil
import threading
from typing import Optional
import numpy as np
import scipy.signal as signal
import torch

from config import DEFAULT_SAMPLE_RATE, MODELS_DIR


class VocalSeparator:
    _CHUNK_SECONDS = 10.0
    _OVERLAP_SECONDS = 1.0

    def __init__(self):
        self._model = None
        self._sample_rate: int = 44100
        self._device: str = "cpu"
        self._lock = threading.RLock()

    def is_loaded(self) -> bool:
        return self._model is not None

    def _lazy_load(self, force_cpu: bool = False) -> None:
        with self._lock:
            target_device = "cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
            if self._model is not None:
                if self._device != target_device:
                    self._model = self._model.to(target_device)
                    self._device = target_device
                return

            import torchaudio

            demucs_dir = MODELS_DIR / "torchaudio_demucs"
            demucs_dir.mkdir(parents=True, exist_ok=True)
            torch.hub.set_dir(str(demucs_dir))

            bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
            self._sample_rate = int(bundle.sample_rate)
            self._device = target_device

            try:
                self._model = bundle.get_model().to(self._device)
            except Exception:
                shutil.rmtree(demucs_dir / "checkpoints", ignore_errors=True)
                demucs_dir.mkdir(parents=True, exist_ok=True)
                self._model = bundle.get_model().to(self._device)

            self._model.eval()

    @staticmethod
    def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr or len(wav) == 0:
            return wav.astype(np.float32, copy=False)
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        return np.asarray(signal.resample_poly(wav, up, down), dtype=np.float32)

    @staticmethod
    def _spectral_voice_gate(wav: np.ndarray, sr: int) -> np.ndarray:
        orig_len = len(wav)
        if orig_len < int(sr * 0.25):
            return wav

        f, t, stft = signal.stft(wav, fs=sr, nperseg=1024, noverlap=768)
        mag = np.abs(stft)
        noise_floor = np.percentile(mag, 15, axis=1, keepdims=True)
        raw_gain = np.clip((mag - 1.35 * noise_floor) / (mag + 1e-9), 0.10, 1.0).astype(np.float32)
        if raw_gain.shape[0] >= 3 and raw_gain.shape[1] >= 5:
            k_freq = np.ones((3, 1), dtype=np.float32) / 3.0
            k_time = np.ones((1, 5), dtype=np.float32) / 5.0
            smooth_gain = signal.convolve2d(raw_gain, k_freq, mode="same", boundary="symm")
            smooth_gain = signal.convolve2d(smooth_gain, k_time, mode="same", boundary="symm")
            smooth_gain = np.clip(smooth_gain, 0.10, 1.0)
        else:
            smooth_gain = raw_gain

        cleaned_stft = stft * smooth_gain
        _, out = signal.istft(cleaned_stft, fs=sr, nperseg=1024, noverlap=768)
        out = np.asarray(out, dtype=np.float32)
        if len(out) >= orig_len:
            return out[:orig_len]
        padded = np.zeros(orig_len, dtype=np.float32)
        padded[: len(out)] = out
        return padded

    def _separate_chunked(self, work_wav: np.ndarray) -> np.ndarray:
        total_len = len(work_wav)
        chunk_len = int(self._sample_rate * self._CHUNK_SECONDS)
        overlap_len = int(self._sample_rate * self._OVERLAP_SECONDS)
        step = max(1, chunk_len - overlap_len)

        if total_len <= chunk_len:
            stereo = np.stack([work_wav, work_wav], axis=0)
            tensor = torch.from_numpy(stereo).unsqueeze(0).to(self._device, dtype=torch.float32)
            ref_std = tensor.std(dim=-1, keepdim=True) + 1e-8
            norm_tensor = tensor / ref_std
            with torch.inference_mode():
                sources = self._model(norm_tensor)
                vocals_stereo = sources[0, 3] * ref_std[0]
                return torch.mean(vocals_stereo, dim=0).detach().cpu().numpy().astype(np.float32)

        out_acc = np.zeros(total_len, dtype=np.float32)
        weight_acc = np.zeros(total_len, dtype=np.float32)

        fade_len = overlap_len
        base_window = np.ones(chunk_len, dtype=np.float32)
        if fade_len > 0 and chunk_len > 2 * fade_len:
            ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            base_window[:fade_len] = ramp
            base_window[-fade_len:] = ramp[::-1]

        for start in range(0, total_len, step):
            end = min(total_len, start + chunk_len)
            seg = work_wav[start:end]
            seg_len = len(seg)
            if seg_len < int(self._sample_rate * 0.25):
                break

            if seg_len < chunk_len:
                pad_seg = np.zeros(chunk_len, dtype=np.float32)
                pad_seg[:seg_len] = seg
            else:
                pad_seg = seg

            stereo = np.stack([pad_seg, pad_seg], axis=0)
            tensor = torch.from_numpy(stereo).unsqueeze(0).to(self._device, dtype=torch.float32)
            ref_std = tensor.std(dim=-1, keepdim=True) + 1e-8
            norm_tensor = tensor / ref_std

            with torch.inference_mode():
                sources = self._model(norm_tensor)
                vocals_stereo = sources[0, 3] * ref_std[0]
                vocals_chunk = (
                    torch.mean(vocals_stereo, dim=0).detach().cpu().numpy().astype(np.float32)[:seg_len]
                )

            win = base_window[:seg_len].copy()
            if start == 0 and seg_len >= fade_len:
                win[:fade_len] = 1.0
            if end == total_len and seg_len >= fade_len:
                win[-fade_len:] = 1.0

            out_acc[start:end] += vocals_chunk * win
            weight_acc[start:end] += win

            if end >= total_len:
                break

        valid = weight_acc > 1e-6
        out_acc[valid] /= weight_acc[valid]
        return out_acc

    def isolate_vocals(self, wav: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        mono = np.asarray(wav, dtype=np.float32)
        if mono.ndim > 1:
            mono = np.mean(mono, axis=-1, dtype=np.float32)

        if len(mono) < int(0.3 * sr):
            return mono

        with self._lock:
            work_wav = self._resample(mono, sr, self._sample_rate)
            try:
                self._lazy_load(force_cpu=False)
                vocals_mono = self._separate_chunked(work_wav)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                err_low = str(exc).lower()
                if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in err_low or "cuda" in err_low:
                    print("[VocalSeparator] Нехватка VRAM для Demucs, переключение инференса на CPU...")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    try:
                        self._lazy_load(force_cpu=True)
                        vocals_mono = self._separate_chunked(work_wav)
                    except Exception as cpu_exc:
                        print(f"[VocalSeparator] Ошибка Demucs на CPU ({cpu_exc}), применён резервный фильтр.")
                        sos = signal.butter(
                            4, [85.0, min(8000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos"
                        )
                        filtered = signal.sosfilt(sos, mono).astype(np.float32)
                        return self._spectral_voice_gate(filtered, sr)
                else:
                    print(f"[VocalSeparator] Сбой Demucs ({exc}), применён резервный фильтр.")
                    sos = signal.butter(
                        4, [85.0, min(8000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos"
                    )
                    filtered = signal.sosfilt(sos, mono).astype(np.float32)
                    return self._spectral_voice_gate(filtered, sr)
            except Exception as exc:
                print(f"[VocalSeparator] Не удалось запустить Demucs ({exc}), применён резервный фильтр.")
                sos = signal.butter(
                    4, [85.0, min(8000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos"
                )
                filtered = signal.sosfilt(sos, mono).astype(np.float32)
                return self._spectral_voice_gate(filtered, sr)

            isolated = self._resample(vocals_mono, self._sample_rate, sr)
            isolated = self._spectral_voice_gate(isolated, sr)
            return isolated

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()