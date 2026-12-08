import math
import os
import subprocess
import uuid
from pathlib import Path
from typing import Tuple
import numpy as np
import scipy.signal as signal
import soundfile as sf

from config import DEFAULT_SAMPLE_RATE, TARGET_RMS


class AudioMatcherAndExporter:

    @staticmethod
    def _to_mono(wav: np.ndarray) -> np.ndarray:
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1, dtype=np.float32)
        return arr

    @staticmethod
    def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        mono = AudioMatcherAndExporter._to_mono(wav)
        if orig_sr == target_sr or len(mono) == 0:
            return mono.astype(np.float32, copy=False)
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        return np.asarray(signal.resample_poly(mono, up, down), dtype=np.float32)

    @staticmethod
    def _extract_active_frames(
        wav: np.ndarray,
        sr: int,
        threshold_db: float = -45.0,
    ) -> np.ndarray:
        frame_len = max(64, int(sr * 0.02))
        if len(wav) < frame_len * 2:
            return wav
        thresh = 10.0 ** (threshold_db / 20.0)
        n_frames = len(wav) // frame_len
        frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms_per_frame = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        active_mask = rms_per_frame > thresh
        if not np.any(active_mask):
            return np.zeros(0, dtype=np.float32)
        return frames[active_mask].reshape(-1)

    @classmethod
    def _compute_active_rms(
        cls,
        wav: np.ndarray,
        sr: int,
        threshold_db: float = -46.0,
    ) -> float:
        active = cls._extract_active_frames(wav, sr, threshold_db=threshold_db)
        if len(active) < int(sr * 0.04):
            return float(np.sqrt(np.mean(np.square(wav)) + 1e-12))
        return float(np.sqrt(np.mean(np.square(active)) + 1e-12))

    @classmethod
    def match_eq_spectrum(
        cls,
        generated_wav: np.ndarray,
        reference_game_wav: np.ndarray,
        sr: int = DEFAULT_SAMPLE_RATE,
        strength: float = 0.75,
    ) -> np.ndarray:
        gen_mono = cls._to_mono(generated_wav)
        ref_mono = cls._to_mono(reference_game_wav)

        if len(gen_mono) < int(0.35 * sr) or len(ref_mono) < int(0.35 * sr):
            return gen_mono

        try:
            gen_active = cls._extract_active_frames(gen_mono, sr, threshold_db=-45.0)
            ref_active = cls._extract_active_frames(ref_mono, sr, threshold_db=-45.0)
            if len(gen_active) < int(0.20 * sr):
                gen_active = gen_mono
            if len(ref_active) < int(0.20 * sr):
                ref_active = ref_mono

            nperseg = min(1024, len(gen_active) // 2, len(ref_active) // 2)
            if nperseg < 128:
                return gen_mono

            freqs, psd_gen = signal.welch(gen_active, fs=sr, nperseg=nperseg)
            _, psd_ref = signal.welch(ref_active, fs=sr, nperseg=nperseg)

            amp_gen = np.sqrt(np.maximum(psd_gen, 0.0) + 1e-12)
            amp_ref = np.sqrt(np.maximum(psd_ref, 0.0) + 1e-12)

            voice_mask = (freqs >= 150.0) & (freqs <= min(4500.0, 0.45 * sr))
            if np.any(voice_mask):
                mean_gen = float(np.mean(amp_gen[voice_mask]))
                mean_ref = float(np.mean(amp_ref[voice_mask]))
                if mean_gen < 1e-6 or mean_ref < 1e-6:
                    return gen_mono
                amp_gen = amp_gen / (mean_gen + 1e-9)
                amp_ref = amp_ref / (mean_ref + 1e-9)

            ratio_db = 20.0 * np.log10((amp_ref + 1e-7) / (amp_gen + 1e-7))
            ratio_db = np.clip(ratio_db * float(strength), -10.0, 10.0)
            if len(ratio_db) >= 15:
                ratio_db = signal.savgol_filter(ratio_db, window_length=15, polyorder=2)
                ratio_db = np.clip(ratio_db, -10.0, 10.0)

            ratio_db[freqs < 60.0] = 0.0
            gain_linear = 10.0 ** (ratio_db / 20.0)
            gain_linear[0] = 0.0
            gain_linear[-1] = 0.0

            norm_freqs = np.clip(freqs / (0.5 * float(sr)), 0.0, 1.0)
            norm_freqs[0] = 0.0
            norm_freqs[-1] = 1.0
            norm_freqs = np.maximum.accumulate(norm_freqs)

            fir_taps = signal.firwin2(129, norm_freqs, gain_linear)
            matched = signal.fftconvolve(gen_mono, fir_taps, mode="same").astype(np.float32)
            if not np.all(np.isfinite(matched)):
                return gen_mono

            orig_rms = cls._compute_active_rms(gen_mono, sr)
            new_rms = cls._compute_active_rms(matched, sr)
            if new_rms > 1e-4 and orig_rms > 1e-4:
                matched = matched * (orig_rms / new_rms)
            peak = float(np.max(np.abs(matched)) + 1e-9)
            if peak > 0.96:
                matched = matched * (0.96 / peak)
            return matched.astype(np.float32)
        except Exception:
            return gen_mono

    @classmethod
    def mix_voiceover_ducking(
        cls,
        orig_game_wav: np.ndarray,
        orig_sr: int,
        ru_tts_wav: np.ndarray,
        ru_sr: int,
        target_sr: int = DEFAULT_SAMPLE_RATE,
        ducking_db: float = -14.0,
        offset_ms: int = 80,
    ) -> np.ndarray:
        orig_resampled = cls.resample(orig_game_wav, orig_sr, target_sr)
        ru_resampled = cls.resample(ru_tts_wav, ru_sr, target_sr)

        ru_active_rms = cls._compute_active_rms(ru_resampled, target_sr)
        if ru_active_rms > 0.0018:
            ru_resampled = ru_resampled * (TARGET_RMS / ru_active_rms)
            ru_peak = float(np.max(np.abs(ru_resampled)) + 1e-9)
            if ru_peak > 0.92:
                ru_resampled = ru_resampled * (0.92 / ru_peak)

        offset_samples = max(0, int(target_sr * (offset_ms / 1000.0)))
        total_len = max(len(orig_resampled), len(ru_resampled) + offset_samples)
        if total_len == 0:
            return np.zeros(target_sr, dtype=np.float32)

        bg = np.zeros(total_len, dtype=np.float32)
        bg[: len(orig_resampled)] = orig_resampled

        fg = np.zeros(total_len, dtype=np.float32)
        fg[offset_samples : offset_samples + len(ru_resampled)] = ru_resampled

        duck_gain = 10.0 ** (float(ducking_db) / 20.0)
        win_len = max(64, int(target_sr * 0.05))
        fg_env = np.convolve(np.abs(fg), np.ones(win_len, dtype=np.float32) / win_len, mode="same")
        is_speaking = (fg_env > 0.007).astype(np.float32)

        lookahead_samples = max(1, int(target_sr * 0.055))
        hold_samples = max(1, int(target_sr * 0.110))
        dilated_mask = np.zeros_like(is_speaking)
        if np.any(is_speaking > 0.5):
            kernel_len = lookahead_samples + hold_samples + 1
            padded = np.pad(is_speaking, (hold_samples, lookahead_samples), mode="constant")
            conv = np.convolve(padded, np.ones(kernel_len, dtype=np.float32), mode="valid")
            dilated_mask = (conv[:total_len] > 0.5).astype(np.float32)

        smooth_len = max(64, int(target_sr * 0.16))
        smooth_mask = np.convolve(
            dilated_mask, np.ones(smooth_len, dtype=np.float32) / smooth_len, mode="same"
        )
        smooth_mask = np.clip(smooth_mask, 0.0, 1.0)

        bg_multiplier = 1.0 - smooth_mask * (1.0 - duck_gain)
        mixed = bg * bg_multiplier + fg

        peak = float(np.max(np.abs(mixed)) + 1e-9)
        if peak > 0.95:
            mixed = mixed * (0.95 / peak)
        return mixed.astype(np.float32)

    @staticmethod
    def _run_ffmpeg_convert(
        tmp_wav: Path,
        output_path: Path,
        fmt: str,
        target_sr: int,
        channels: int,
    ) -> bool:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(tmp_wav),
            "-ar",
            str(int(target_sr)),
            "-ac",
            str(int(channels)),
        ]
        if fmt == "mp3":
            cmd.extend(["-codec:a", "libmp3lame", "-b:a", "192k"])
        elif fmt == "ogg":
            cmd.extend(["-codec:a", "libvorbis", "-qscale:a", "6"])
        elif fmt == "flac":
            cmd.extend(["-codec:a", "flac"])

        cmd.append(str(output_path))
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=120,
                creationflags=creationflags,
            )
            return (
                res.returncode == 0
                and output_path.exists()
                and output_path.stat().st_size > 128
            )
        except Exception:
            return False

    @classmethod
    def export_audio_file(
        cls,
        wav: np.ndarray,
        current_sr: int,
        output_path: Path,
        target_sr: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
        export_format: str = "wav",
        normalize_rms: bool = True,
    ) -> Tuple[Path, float]:
        out_wav = cls.resample(wav, current_sr, target_sr)
        if len(out_wav) == 0:
            out_wav = np.zeros(target_sr, dtype=np.float32)

        if normalize_rms:
            active_rms = cls._compute_active_rms(out_wav, target_sr, threshold_db=-46.0)
            if active_rms > 0.0018:
                gain = min(12.0, TARGET_RMS / active_rms)
                out_wav = out_wav * gain

        peak = float(np.max(np.abs(out_wav)) + 1e-9)
        if peak > 0.95:
            out_wav = out_wav * (0.95 / peak)

        duration = len(out_wav) / float(target_sr)

        if int(channels) == 2 and out_wav.ndim == 1:
            data_to_write = np.column_stack([out_wav, out_wav])
        else:
            data_to_write = out_wav

        fmt = export_format.lower().strip().lstrip(".") or "wav"
        output_path = Path(output_path).with_suffix(f".{fmt}")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        written_ok = False
        try:
            if fmt == "wav":
                sf.write(str(output_path), data_to_write, target_sr, subtype="PCM_16")
                written_ok = True
            elif fmt == "flac":
                sf.write(str(output_path), data_to_write, target_sr, format="FLAC", subtype="PCM_16")
                written_ok = True
            elif fmt == "ogg":
                try:
                    sf.write(str(output_path), data_to_write, target_sr, format="OGG", subtype="VORBIS")
                    written_ok = output_path.exists() and output_path.stat().st_size > 64
                except Exception:
                    written_ok = False
            elif fmt == "mp3":
                try:
                    sf.write(str(output_path), data_to_write, target_sr, format="MP3")
                    written_ok = output_path.exists() and output_path.stat().st_size > 128
                except Exception:
                    written_ok = False
            else:
                sf.write(str(output_path), data_to_write, target_sr, subtype="PCM_16")
                written_ok = True
        except Exception:
            written_ok = False

        if not written_ok and fmt in ("mp3", "ogg", "flac"):
            tmp_wav = output_path.parent / f".tmp_export_{uuid.uuid4().hex[:8]}.wav"
            try:
                sf.write(str(tmp_wav), data_to_write, target_sr, subtype="PCM_16")
                written_ok = cls._run_ffmpeg_convert(
                    tmp_wav=tmp_wav,
                    output_path=output_path,
                    fmt=fmt,
                    target_sr=target_sr,
                    channels=int(channels),
                )
            finally:
                tmp_wav.unlink(missing_ok=True)

        if not written_ok:
            if output_path.exists() and output_path.stat().st_size == 0:
                output_path.unlink(missing_ok=True)
            fallback_path = output_path.with_suffix(".wav")
            sf.write(str(fallback_path), data_to_write, target_sr, subtype="PCM_16")
            return fallback_path, duration

        return output_path, duration