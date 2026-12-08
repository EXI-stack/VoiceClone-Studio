import threading
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from PySide6.QtCore import QThread, Signal

from config import CROSSFADE_MS, DEFAULT_CFG_STRENGTH, DEFAULT_EMOTION_CATEGORIES, DEFAULT_SAMPLE_RATE
from core.asr_engine import ASREngine
from core.audio_processor import AudioPreprocessor
from core.mod_localization import GameModLocalizationEngine
from core.text_processor import RussianAccentizer
from core.tts_engines import F5TTSRussianEngine, LongFormSynthesizer
from database import DatabaseManager

try:
    from ui.dialogs.error_dialog import format_exception_report
except ImportError:
    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


class TranscribeRefWorker(QThread):
    status_update = Signal(str)
    finished_ok = Signal(str, str, object, str, float, float)
    failed = Signal(str)

    def __init__(
        self,
        source_files: List[Path],
        target_ref_path: Path,
        target_full_path: Path,
        clips_dir: Path,
        keep_full_audio: bool = False,
        isolate_vocals: bool = False,
        whisper_size: str = "small",
    ):
        super().__init__()
        self.source_files = source_files
        self.target_ref_path = target_ref_path
        self.target_full_path = target_full_path
        self.clips_dir = clips_dir
        self.keep_full_audio = keep_full_audio
        self.isolate_vocals = isolate_vocals
        self.whisper_size = whisper_size
        self.last_error_summary: str = ""
        self.last_error_log: str = ""
        self.last_quality_report: Optional[Dict[str, Any]] = None

    def run(self) -> None:
        asr = ASREngine(model_size=self.whisper_size)
        try:
            n_files = len(self.source_files)
            iso_msg = " + ИИ-очистка от музыки/шума" if self.isolate_vocals else ""
            self.status_update.emit(
                f"Очистка{iso_msg}, нормализация громкости и сборка эталона из {n_files} файл(ов)..."
            )
            ref_path, full_path, saved_clips, ref_dur, full_dur = (
                AudioPreprocessor.process_multiple_reference_files(
                    input_paths=self.source_files,
                    ref_output_path=self.target_ref_path,
                    full_output_path=self.target_full_path,
                    clips_output_dir=self.clips_dir,
                    keep_full_audio=self.keep_full_audio,
                    isolate_vocals=self.isolate_vocals,
                )
            )

            try:
                raw_clip_samples: Optional[int] = None
                raw_clip_ratio: Optional[float] = None
                if full_dur <= 60.0:
                    raw_clip_samples, raw_clip_ratio = AudioPreprocessor.measure_raw_clipping(
                        self.source_files
                    )
                ref_wav, ref_sr = AudioPreprocessor.load_audio(ref_path, DEFAULT_SAMPLE_RATE)
                self.last_quality_report = AudioPreprocessor.analyze_reference_quality(
                    ref_wav,
                    ref_sr,
                    raw_clipping_samples=raw_clip_samples,
                    raw_clipping_ratio=raw_clip_ratio,
                )
            except Exception:
                self.last_quality_report = None

            single_manual_text = ""
            if len(self.source_files) == 1 and abs(full_dur - ref_dur) < 0.25:
                txt_candidate = self.source_files[0].with_suffix(".txt")
                if txt_candidate.exists():
                    try:
                        single_manual_text = txt_candidate.read_text(
                            encoding="utf-8", errors="ignore"
                        ).strip()
                    except Exception:
                        single_manual_text = ""

            if single_manual_text:
                text = single_manual_text
            else:
                self.status_update.emit(
                    f"Распознавание речи эталона через Faster-Whisper [{self.whisper_size}] ({ref_dur:.1f} сек)..."
                )
                text = asr.transcribe(ref_path, language="ru")
            if text and text.strip():
                try:
                    accentizer = RussianAccentizer()
                    text = accentizer.process(text.strip())
                except Exception:
                    pass

            self.finished_ok.emit(
                str(ref_path),
                str(full_path),
                [str(p) for p in saved_clips],
                text,
                ref_dur,
                full_dur,
            )
        except Exception as exc:
            summary, full_log = format_exception_report("Подготовка и распознавание эталона голоса", exc)
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)
        finally:
            asr.unload()


class AsyncJobQueueWorker(QThread):
    job_started = Signal(int, str)
    job_progress = Signal(int, int, int, str)
    job_completed = Signal(int, str, float, object, bool)
    job_failed = Signal(int, str)
    queue_changed = Signal()

    SUPPORTED_JOB_TYPES = {
        "tts",
        "tts_synthesis",
        "tts_long",
        "tts_studio",
        "studio_tts",
        "speech",
    }

    def __init__(self, db: DatabaseManager, synthesizer: LongFormSynthesizer):
        super().__init__()
        self.db = db
        self.synthesizer = synthesizer
        self._stop_all = False
        self._state_lock = threading.Lock()
        self._wake_pending = False
        self._current_job_id: Optional[int] = None
        self._current_cancel_event: Optional[threading.Event] = None
        self._pre_cancelled_jobs: Set[int] = set()
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

        try:
            self.db.recover_stuck_jobs()
        except Exception:
            pass

    def kick(self) -> None:
        with self._state_lock:
            self._wake_pending = True
            self._stop_all = False
            if not self.isRunning():
                self.start()

    def stop(self) -> None:
        with self._state_lock:
            self._stop_all = True
            self._wake_pending = False
            if self._current_cancel_event is not None:
                self._current_cancel_event.set()
        self.synthesizer.cancel()

    def cancel_current_job(self, job_id: Optional[int] = None) -> None:
        with self._state_lock:
            if job_id is not None and job_id != self._current_job_id:
                self._pre_cancelled_jobs.add(int(job_id))
                try:
                    self.db.complete_job(
                        job_id=int(job_id),
                        output_path="",
                        duration_sec=0.0,
                        status="cancelled",
                        message="Отменено пользователем в очереди",
                    )
                except Exception:
                    pass
                self.queue_changed.emit()
                return

            if self._current_cancel_event is not None:
                self._current_cancel_event.set()
        self.synthesizer.cancel()

    def run(self) -> None:
        while True:
            with self._state_lock:
                if self._stop_all:
                    break
                self._wake_pending = False

            job = self.db.get_next_pending_job()
            if not job:
                with self._state_lock:
                    if self._wake_pending and not self._stop_all:
                        continue
                    break

            job_id = int(job["id"])
            job_type = str(job.get("job_type") or "tts").strip().lower()
            title = job.get("title", f"Задача #{job_id}")
            payload: Dict[str, Any] = job.get("payload") or {}

            cancel_event = threading.Event()
            with self._state_lock:
                if job_id in self._pre_cancelled_jobs:
                    self._pre_cancelled_jobs.discard(job_id)
                    cancel_event.set()
                self._current_job_id = job_id
                self._current_cancel_event = cancel_event

            if cancel_event.is_set():
                self.db.complete_job(
                    job_id=job_id,
                    output_path="",
                    duration_sec=0.0,
                    status="cancelled",
                    message="Отменено до старта",
                )
                self.queue_changed.emit()
                continue

            self.db.update_job_progress(job_id, "running", 0, "Подготовка к генерации...")
            self.job_started.emit(job_id, title)
            self.queue_changed.emit()

            try:
                if job_type and job_type not in self.SUPPORTED_JOB_TYPES:
                    raise ValueError(f"Неподдерживаемый тип задачи очереди: «{job_type}».")

                active_acc = self.db.get_setting("accent_model", "accentik")
                RussianAccentizer.set_active_engine_key(active_acc)

                profile_id = payload.get("profile_id")
                all_profiles = self.db.get_profiles()
                if profile_id is not None:
                    profile = self.db.get_profile_by_id(int(profile_id))
                    if not profile:
                        raise ValueError(
                            f"Голосовой профиль (ID={profile_id}) не найден в базе данных (возможно, он был удалён)."
                        )
                else:
                    profile = all_profiles[0] if all_profiles else None
                    if not profile:
                        raise ValueError("Нет доступных голосовых профилей для синтеза.")

                speaker_map_ids: Dict[str, int] = payload.get("speaker_map_ids") or {}
                speaker_profiles_map: Dict[str, Dict] = {}
                profiles_by_id = {p["id"]: p for p in all_profiles}
                for sp_name, p_id in speaker_map_ids.items():
                    if int(p_id) in profiles_by_id:
                        speaker_profiles_map[sp_name] = profiles_by_id[int(p_id)]

                lexicon_rules = self.db.get_pronunciation_rules(only_enabled=True)
                eq_ref_str = payload.get("eq_reference_wav_path", "")
                eq_ref_path = Path(eq_ref_str) if (eq_ref_str and Path(eq_ref_str).exists()) else None

                def _on_prog(cur: int, tot: int, msg: str) -> None:
                    pct = int((cur / max(1, tot)) * 100)
                    self.db.update_job_progress(job_id, "running", pct, msg)
                    self.job_progress.emit(job_id, cur, tot, msg)

                out_path, duration, takes_paths = self.synthesizer.synthesize_long_text(
                    engine_name=payload.get("engine_name", F5TTSRussianEngine.name),
                    profile=profile,
                    raw_text=payload.get("text", ""),
                    output_path=Path(payload["output_path"]),
                    speed=float(payload.get("speed", 1.0)),
                    nfe_step=int(payload.get("nfe_step", 32)),
                    cfg_strength=float(payload.get("cfg_strength", DEFAULT_CFG_STRENGTH)),
                    sentence_pause_ms=int(payload.get("sentence_pause_ms", 320)),
                    paragraph_pause_ms=int(payload.get("paragraph_pause_ms", 750)),
                    crossfade_ms=CROSSFADE_MS,
                    apply_accents=bool(payload.get("apply_accents", True)),
                    use_finetuned_weights=bool(payload.get("use_finetuned", True)),
                    emotion_category=payload.get("emotion_category", DEFAULT_EMOTION_CATEGORIES[0]),
                    multi_speaker_mode=bool(payload.get("multi_speaker_mode", False)),
                    speaker_profiles_map=speaker_profiles_map,
                    lexicon_rules=lexicon_rules,
                    takes_count=int(payload.get("takes_count", 1)),
                    eq_reference_wav_path=eq_ref_path,
                    export_sr=int(payload.get("export_sr", DEFAULT_SAMPLE_RATE)),
                    export_format=str(payload.get("export_format", "wav")),
                    export_channels=int(payload.get("export_channels", 1)),
                    progress_callback=_on_prog,
                    cancel_event=cancel_event,
                )

                was_cancelled = bool(cancel_event.is_set() or self.synthesizer._cancel_requested)
                takes_str_list = [str(p) for p in takes_paths]
                final_status = "cancelled" if was_cancelled else "completed"
                final_msg = "Остановлено (часть сохранена)" if was_cancelled else f"Готово ({duration:.1f} сек)"

                self.db.complete_job(
                    job_id=job_id,
                    output_path=str(out_path),
                    duration_sec=duration,
                    takes_paths=takes_str_list,
                    status=final_status,
                    message=final_msg,
                )
                self.db.log_generation(
                    profile_id=profile["id"],
                    profile_name=profile["name"],
                    engine_name=payload.get("engine_name", F5TTSRussianEngine.name),
                    text_length=len(payload.get("text", "")),
                    duration_sec=duration,
                    output_path=str(out_path),
                    takes_paths=takes_str_list,
                )
                self.job_completed.emit(job_id, str(out_path), duration, takes_str_list, was_cancelled)
                self.queue_changed.emit()
            except InterruptedError as cancel_exc:
                self.db.complete_job(
                    job_id=job_id,
                    output_path="",
                    duration_sec=0.0,
                    status="cancelled",
                    message=str(cancel_exc),
                )
                self.job_failed.emit(job_id, str(cancel_exc))
                self.queue_changed.emit()
            except Exception as exc:
                summary, full_log = format_exception_report(f"Синтез речи (Задача #{job_id}: {title})", exc)
                self.last_error_summary = summary
                self.last_error_log = full_log
                print(f"[AsyncJobQueueWorker] Ошибка задачи #{job_id}:\n{full_log}")
                self.db.complete_job(
                    job_id=job_id,
                    output_path="",
                    duration_sec=0.0,
                    status="failed",
                    message=f"Ошибка: {summary.splitlines()[0]}",
                    error_log=full_log,
                )
                self.job_failed.emit(job_id, summary)
                self.queue_changed.emit()
            finally:
                with self._state_lock:
                    self._current_job_id = None
                    self._current_cancel_event = None


class ModBatchWorker(QThread):
    progress = Signal(int, int, str)
    line_done = Signal(int, str, str, float, object)
    finished_ok = Signal(int)
    failed = Signal(str)

    def __init__(
        self,
        mod_engine: GameModLocalizationEngine,
        project: Dict[str, Any],
        lines_to_process: List[Dict[str, Any]],
        engine_name: str,
        speed: float,
        nfe_step: int,
        cfg_strength: float,
        apply_accents: bool,
    ):
        super().__init__()
        self.mod_engine = mod_engine
        self.project = project
        self.lines_to_process = lines_to_process
        self.engine_name = engine_name
        self.speed = speed
        self.nfe_step = nfe_step
        self.cfg_strength = cfg_strength
        self.apply_accents = apply_accents
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

    def run(self) -> None:
        try:
            count = self.mod_engine.process_mod_lines(
                project=self.project,
                lines_to_process=self.lines_to_process,
                engine_name=self.engine_name,
                speed=self.speed,
                nfe_step=self.nfe_step,
                cfg_strength=self.cfg_strength,
                apply_accents=self.apply_accents,
                progress_callback=lambda c, t, m: self.progress.emit(c, t, m),
                line_done_callback=lambda lid, st, p, d, tks: self.line_done.emit(lid, st, p, d, tks),
            )
            self.finished_ok.emit(count)
        except Exception as exc:
            summary, full_log = format_exception_report("Пакетная озвучка русификатора игры", exc)
            self.last_error_summary = summary
            self.last_error_log = full_log
            print(f"[ModBatchWorker] Ошибка пакетной озвучки мода:\n{full_log}")
            self.failed.emit(summary)