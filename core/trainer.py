import csv
import gc
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from config import (
    DATASETS_DIR,
    DEFAULT_SAMPLE_RATE,
    F5_RU_CKPT_FILENAME,
    F5_RU_REPO_ID,
    F5_RU_VOCAB_FILENAME,
    F5_RU_REVISION,
    FINETUNE_DEFAULT_CONFIG,
    MODELS_DIR,
    VOCOS_REPO_ID,
    VOCOS_REVISION,
)
from core.asr_engine import ASREngine
from core.audio_processor import AudioPreprocessor
from core.text_processor import RussianAccentizer
from core.model_integrity import download_pinned_snapshot, revision_matches


@dataclass
class DatasetItem:
    wav_name: str
    wav_path: Path
    duration_sec: float
    transcript: str


class VoiceTrainerPipeline:
    UNRECOGNIZED_PLACEHOLDER = "Текст не распознан."

    def __init__(self, whisper_size: str = "small"):
        self.asr = ASREngine(model_size=whisper_size)
        self.accentizer = RussianAccentizer()
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    @staticmethod
    def get_dataset_dir_for_profile(profile_name: str) -> Path:
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in profile_name.strip())
        return DATASETS_DIR / safe_name

    @classmethod
    def pick_best_dataset_reference(cls, dataset_dir: Path) -> Optional[DatasetItem]:
        items = cls.load_metadata(dataset_dir)
        valid = [
            it
            for it in items
            if it.wav_path.exists()
            and it.transcript.strip()
            and it.transcript.strip() != cls.UNRECOGNIZED_PLACEHOLDER
            and len(it.transcript.strip()) >= 12
        ]
        if not valid:
            return None

        def _score_item(it: DatasetItem) -> float:
            d = it.duration_sec
            txt = it.transcript.strip()
            dur_score = 2.0 if 5.5 <= d <= 9.8 else (1.4 if 4.0 <= d <= 11.2 else 0.7)
            punct_bonus = 1.25 if txt[-1] in ".!?" else 0.9
            accent_bonus = 1.15 if "+" in txt else 1.0
            return dur_score * punct_bonus * accent_bonus

        valid.sort(key=_score_item, reverse=True)
        return valid[0]

    def prepare_dataset_from_files(
        self,
        profile_name: str,
        audio_files: List[Path],
        apply_accents: bool = True,
        group_short_clips: bool = True,
        append_existing: bool = False,
        isolate_vocals: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[Path, List[DatasetItem]]:
        self._stop_requested = False
        dataset_dir = self.get_dataset_dir_for_profile(profile_name)
        wavs_dir = dataset_dir / "wavs"

        existing_items: List[DatasetItem] = []
        if append_existing and wavs_dir.exists() and (dataset_dir / "metadata.csv").exists():
            existing_items = self.load_metadata(dataset_dir)
        else:
            if wavs_dir.exists():
                shutil.rmtree(wavs_dir, ignore_errors=True)
            wavs_dir.mkdir(parents=True, exist_ok=True)

        wavs_dir.mkdir(parents=True, exist_ok=True)

        manual_text_clips: List[Tuple[np.ndarray, str]] = []
        raw_unlabeled_clips: List[np.ndarray] = []

        total_files = len(audio_files)
        try:
            for f_idx, file_path in enumerate(audio_files):
                if self._stop_requested:
                    break
                if progress_callback:
                    iso_tag = " + AI-очистка от музыки" if isolate_vocals else ""
                    progress_callback(
                        f_idx + 1,
                        total_files,
                        f"Обработка и VAD-нарезка{iso_tag} ({f_idx + 1}/{total_files}): {file_path.name}...",
                    )
                try:
                    wav, sr = AudioPreprocessor.load_audio(file_path, DEFAULT_SAMPLE_RATE)
                    wav = AudioPreprocessor.clean_and_normalize(wav, sr, isolate_vocals=isolate_vocals)
                    if len(wav) < int(0.45 * sr):
                        continue

                    txt_companion = file_path.with_suffix(".txt")
                    manual_txt = ""
                    if txt_companion.exists():
                        try:
                            manual_txt = txt_companion.read_text(encoding="utf-8", errors="ignore").strip()
                        except Exception:
                            manual_txt = ""

                    if manual_txt and len(wav) <= int(11.5 * sr):
                        manual_text_clips.append((wav, manual_txt))
                    elif len(wav) > int(10.5 * sr):
                        clips = AudioPreprocessor.split_by_silence(wav, sr, min_len_s=3.2, max_len_s=10.0)
                        raw_unlabeled_clips.extend(clips)
                    else:
                        raw_unlabeled_clips.append(wav)
                except Exception:
                    continue
        finally:
            if isolate_vocals:
                AudioPreprocessor.unload_separator()

        if not manual_text_clips and not raw_unlabeled_clips and not existing_items:
            raise ValueError("Не удалось выделить речевые фрагменты из выбранных файлов.")

        if group_short_clips and raw_unlabeled_clips and not self._stop_requested:
            if progress_callback:
                progress_callback(
                    0,
                    len(raw_unlabeled_clips),
                    "Компоновка коротких реплик в оптимальные сэмплы (4–9 сек)...",
                )
            grouped_unlabeled = AudioPreprocessor.group_short_clips(raw_unlabeled_clips, sr=DEFAULT_SAMPLE_RATE)
        else:
            grouped_unlabeled = raw_unlabeled_clips

        combined_tasks: List[Tuple[np.ndarray, Optional[str]]] = []
        for wav_arr, m_txt in manual_text_clips:
            combined_tasks.append((wav_arr, m_txt))
        for wav_arr in grouped_unlabeled:
            combined_tasks.append((wav_arr, None))

        new_items: List[DatasetItem] = []
        total_clips = len(combined_tasks)

        start_index = 1
        if existing_items:
            max_num = 0
            for it in existing_items:
                digits = "".join(c for c in it.wav_name if c.isdigit())
                if digits:
                    max_num = max(max_num, int(digits))
            start_index = max_num + 1

        need_asr = any(pre_txt is None for _, pre_txt in combined_tasks)

        try:
            if total_clips > 0 and not self._stop_requested:
                if need_asr:
                    if progress_callback:
                        progress_callback(0, total_clips, "Инициализация модели распознавания Faster-Whisper...")
                    self.asr.load()

                if apply_accents:
                    acc_name = (
                        "Accentik (TeraSpace/accentik)"
                        if RussianAccentizer.get_active_engine_key() == "accentik"
                        else "RUAccent Turbo 3.1"
                    )
                    if progress_callback:
                        progress_callback(0, total_clips, f"Инициализация расстановщика ударений {acc_name}...")
                    self.accentizer.process("тест")

                for idx, (clip, preset_text) in enumerate(combined_tasks):
                    if self._stop_requested:
                        if progress_callback:
                            progress_callback(idx, total_clips, "Подготовка датасета остановлена пользователем.")
                        break

                    file_num = start_index + idx
                    wav_name = f"clip_{file_num:04d}.wav"
                    wav_path = wavs_dir / wav_name
                    sf.write(str(wav_path), clip, DEFAULT_SAMPLE_RATE, subtype="PCM_16")
                    dur = round(len(clip) / float(DEFAULT_SAMPLE_RATE), 2)

                    if preset_text:
                        if progress_callback:
                            progress_callback(
                                idx + 1,
                                total_clips,
                                f"Применение готового текста для сэмпла {idx + 1}/{total_clips} ({dur} сек)...",
                            )
                        text = preset_text.strip()
                        if apply_accents:
                            text = self.accentizer.process(text)
                    else:
                        if progress_callback:
                            progress_callback(
                                idx + 1,
                                total_clips,
                                f"Распознавание сэмпла {idx + 1}/{total_clips} ({dur} сек)...",
                            )
                        text = self.asr.transcribe(wav_path, language="ru")
                        if not text:
                            text = self.UNRECOGNIZED_PLACEHOLDER
                        elif apply_accents:
                            text = self.accentizer.process(text)

                    new_items.append(
                        DatasetItem(
                            wav_name=wav_name,
                            wav_path=wav_path,
                            duration_sec=dur,
                            transcript=text,
                        )
                    )
        finally:
            self.asr.unload()

        combined_items = existing_items + new_items
        self.save_metadata(dataset_dir, combined_items)
        return dataset_dir, combined_items

    @staticmethod
    def save_metadata(dataset_dir: Path, items: List[DatasetItem]) -> Path:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        meta_path = dataset_dir / "metadata.csv"
        with open(meta_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="|")
            writer.writerow(["audio_file", "text", "duration"])
            for item in items:
                writer.writerow([f"wavs/{item.wav_name}", item.transcript.strip(), item.duration_sec])
        return meta_path

    @staticmethod
    def load_metadata(dataset_dir: Path) -> List[DatasetItem]:
        meta_path = dataset_dir / "metadata.csv"
        if not meta_path.exists():
            return []
        items: List[DatasetItem] = []
        with open(meta_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            _ = next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                rel_path, text = row[0], row[1]
                dur = float(row[2]) if len(row) > 2 else 0.0
                wav_path = dataset_dir / rel_path
                if wav_path.exists():
                    items.append(
                        DatasetItem(
                            wav_name=wav_path.name,
                            wav_path=wav_path,
                            duration_sec=dur,
                            transcript=text,
                        )
                    )
        return items

    @staticmethod
    def _load_vocab_map(vocab_path: Path, model_obj) -> Dict[str, int]:
        if hasattr(model_obj, "vocab_char_map") and model_obj.vocab_char_map:
            return model_obj.vocab_char_map
        vocab_map: Dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                ch = line.rstrip("\r\n")
                vocab_map[ch] = idx
        return vocab_map

    def run_finetuning(
        self,
        dataset_dir: Path,
        epochs: int = FINETUNE_DEFAULT_CONFIG["epochs"],
        learning_rate: float = FINETUNE_DEFAULT_CONFIG["learning_rate"],
        log_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[Path, Path]:
        self._stop_requested = False
        raw_items = self.load_metadata(dataset_dir)
        items = [
            it
            for it in raw_items
            if it.transcript
            and len(it.transcript.strip()) > 2
            and it.transcript.strip() != self.UNRECOGNIZED_PLACEHOLDER
            and 1.0 <= it.duration_sec <= 12.0
        ]
        if not items:
            raise ValueError("В датасете нет валидных распознанных сэмплов (1–12 сек) для обучения.")

        def log(msg: str) -> None:
            if log_callback:
                log_callback(msg)

        accented_count = sum(1 for it in items if "+" in it.transcript)
        if accented_count < max(1, int(len(items) * 0.35)):
            acc_title = (
                "Accentik (TeraSpace/accentik)"
                if RussianAccentizer.get_active_engine_key() == "accentik"
                else "RUAccent Turbo 3.1"
            )
            log(f"0/4: Авто-разметка ударений (+) и буквы ё в датасете через {acc_title}...")
            updated_any = False
            for it in raw_items:
                if (
                    it.transcript
                    and it.transcript.strip() != self.UNRECOGNIZED_PLACEHOLDER
                    and "+" not in it.transcript
                ):
                    it.transcript = self.accentizer.process(it.transcript)
                    updated_any = True
            if updated_any:
                self.save_metadata(dataset_dir, raw_items)
            RussianAccentizer.unload_all()

        log("1/4: Проверка базовых весов F5-TTS Russian...")
        from huggingface_hub import hf_hub_download

        base_ckpt = hf_hub_download(
            repo_id=F5_RU_REPO_ID,
            filename=F5_RU_CKPT_FILENAME,
            revision=F5_RU_REVISION,
            cache_dir=str(MODELS_DIR),
        )
        base_vocab = hf_hub_download(
            repo_id=F5_RU_REPO_ID,
            filename=F5_RU_VOCAB_FILENAME,
            revision=F5_RU_REVISION,
            cache_dir=str(MODELS_DIR),
        )

        out_dir = dataset_dir / "checkpoints"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_vocab = out_dir / "vocab.txt"
        shutil.copy2(base_vocab, out_vocab)
        out_ckpt = out_dir / "model_finetuned.safetensors"

        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"2/4: Инициализация архитектуры F5-TTS на {device.upper()}...")

        from f5_tts.api import F5TTS
        from f5_tts.model.utils import list_str_to_idx

        vocos_dir = MODELS_DIR / "vocos"
        if not revision_matches(vocos_dir, VOCOS_REVISION):
            download_pinned_snapshot(VOCOS_REPO_ID, VOCOS_REVISION, vocos_dir)
        f5_wrapper = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=str(base_ckpt),
            vocab_file=str(out_vocab),
            vocoder_local_path=str(vocos_dir),
            device=device,
        )

        if hasattr(f5_wrapper, "vocoder") and f5_wrapper.vocoder is not None:
            del f5_wrapper.vocoder
            f5_wrapper.vocoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model = f5_wrapper.ema_model.float()
        vocab_char_map = self._load_vocab_map(out_vocab, model)

        model.train()
        trainable_params = []
        frozen_count = 0
        for name, param in model.named_parameters():
            if "text_embed" in name:
                param.requires_grad = False
                frozen_count += 1
            else:
                param.requires_grad = True
                trainable_params.append(param)

        log(
            f"  [Защита дикции и ударений]: текстовый энкодер заморожен ({frozen_count} тензоров), "
            f"обучается акустический тембр ({len(trainable_params)} тензоров)."
        )

        max_samples = int(10.2 * DEFAULT_SAMPLE_RATE)
        cached_samples: List[Tuple[str, np.ndarray, torch.Tensor]] = []
        for it in items:
            try:
                wav_np, _ = AudioPreprocessor.load_audio(it.wav_path, DEFAULT_SAMPLE_RATE)
                if len(wav_np) > max_samples:
                    wav_np = wav_np[:max_samples]
                transcript_str = it.transcript.strip()
                if transcript_str and transcript_str[-1] not in ".!?…":
                    transcript_str += "."
                transcript_str += " "
                t_tokens = list_str_to_idx([list(transcript_str)], vocab_char_map)
                cached_samples.append((it.wav_name, wav_np, t_tokens))
            except Exception:
                continue

        if not cached_samples:
            raise ValueError("Не удалось подготовить сэмплы в памяти.")

        ema_decay = 0.92
        ema_shadow: Dict[str, torch.Tensor] = {
            k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()
        }

        effective_lr = min(float(learning_rate), 2.5e-5)
        grad_accum = max(4, int(FINETUNE_DEFAULT_CONFIG["grad_accumulation_steps"]))
        total_steps = epochs * len(cached_samples)
        total_opt_steps = max(1, math.ceil(total_steps / grad_accum))
        warmup_opt_steps = min(int(FINETUNE_DEFAULT_CONFIG.get("warmup_steps", 20)), max(1, total_opt_steps // 4))
        optimizer = AdamW(trainable_params, lr=effective_lr, weight_decay=1e-4, foreach=False)

        def _lr_lambda(opt_step: int) -> float:
            if opt_step < warmup_opt_steps:
                return float(opt_step + 1) / float(max(1, warmup_opt_steps))
            progress = float(opt_step - warmup_opt_steps) / float(max(1, total_opt_steps - warmup_opt_steps))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
        use_amp = device == "cuda"
        use_bf16 = use_amp and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

        current_step = 0
        log(
            f"3/4: Старт обучения! Эпох: {epochs} | Сэмплов в ОЗУ: {len(cached_samples)} | "
            f"Режим: {'BF16' if use_bf16 else 'FP16'} (Оптимизировано под 8 ГБ VRAM)"
        )

        try:
            for epoch in range(1, epochs + 1):
                if self._stop_requested:
                    log("Обучение остановлено пользователем. Сохраняем накопленные EMA-веса...")
                    break

                random.shuffle(cached_samples)
                epoch_loss = 0.0
                valid_batches = 0
                optimizer.zero_grad(set_to_none=True)

                for i, (wav_name, wav_np, t_tokens) in enumerate(cached_samples):
                    if self._stop_requested:
                        break

                    audio_tensor = torch.from_numpy(wav_np).unsqueeze(0).to(device, non_blocking=True)
                    text_tokens = t_tokens.to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        loss, _, _ = model(audio_tensor, text=text_tokens)
                        loss = loss / grad_accum

                    current_step += 1

                    if not torch.isfinite(loss):
                        if progress_callback:
                            progress_callback(current_step, total_steps)
                        continue

                    scaler.scale(loss).backward()
                    step_loss = float(loss.item()) * grad_accum
                    epoch_loss += step_loss
                    valid_batches += 1

                    if (i + 1) % grad_accum == 0 or (i + 1) == len(cached_samples):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 0.8)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()

                    if progress_callback:
                        progress_callback(current_step, total_steps)

                    if len(cached_samples) <= 10 or (i + 1) % 10 == 0:
                        cur_lr = scheduler.get_last_lr()[0]
                        log(
                            f"  -> Эпоха {epoch}/{epochs} | Сэмпл {i + 1}/{len(cached_samples)} | "
                            f"Loss: {step_loss:.4f} | LR: {cur_lr:.6f}"
                        )
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        v_cpu = v.detach().cpu().float()
                        ema_shadow[k].mul_(ema_decay).add_(v_cpu, alpha=1.0 - ema_decay)

                avg_loss = epoch_loss / max(1, valid_batches)
                log(f"Эпоха [{epoch}/{epochs}] завершена | Средний Loss: {avg_loss:.4f}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            log("4/4: Сохранение сглаженных EMA-весов голосового профиля на диск...")
            flat_ema_dict = {
                f"ema_model.{k}": v.to(torch.float16).contiguous()
                for k, v in ema_shadow.items()
            }
            try:
                from safetensors.torch import save_file

                save_file(flat_ema_dict, str(out_ckpt))
            except Exception:
                out_ckpt = out_dir / "model_finetuned.pt"
                torch.save({"ema_model_state_dict": flat_ema_dict}, str(out_ckpt))

            log(f"Дообучение успешно завершено! Файл весов: {out_ckpt.name}")
            return out_ckpt, out_vocab

        finally:
            cached_samples.clear()
            del model
            del f5_wrapper
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()