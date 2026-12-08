import threading
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PySide6.QtCore import QThread, Signal

from core.model_manager import ModelAndVRAMManager
from core.trainer import VoiceTrainerPipeline

try:
    from ui.dialogs.error_dialog import format_exception_report
except ImportError:
    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


class FineTuneWorker(QThread):
    log_msg = Signal(str)
    progress = Signal(int, int)
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(self, trainer: VoiceTrainerPipeline, dataset_dir: Path, epochs: int, lr: float):
        super().__init__()
        self.trainer = trainer
        self.dataset_dir = dataset_dir
        self.epochs = epochs
        self.lr = lr
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

    def run(self) -> None:
        try:
            ckpt_path, vocab_path = self.trainer.run_finetuning(
                dataset_dir=self.dataset_dir,
                epochs=self.epochs,
                learning_rate=self.lr,
                log_callback=lambda m: self.log_msg.emit(m),
                progress_callback=lambda c, t: self.progress.emit(c, t),
            )
            self.finished_ok.emit(str(ckpt_path), str(vocab_path))
        except Exception as exc:
            summary, full_log = format_exception_report(
                f"Глубокое обучение Fine-Tuning ({self.dataset_dir.name})", exc
            )
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)


class ModelDownloadWorker(QThread):
    status_msg = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, model_key: str, whisper_size: str = "small"):
        super().__init__()
        self.model_key = model_key
        self.whisper_size = whisper_size
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

    def run(self) -> None:
        try:
            res = ModelAndVRAMManager.download_model(
                model_key=self.model_key,
                whisper_size=self.whisper_size,
                progress_callback=lambda m: self.status_msg.emit(m),
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            summary, full_log = format_exception_report(
                f"Скачивание модели нейросети ({self.model_key})", exc
            )
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)


class ModelPackDownloadWorker(QThread):
    """Фоновый воркер последовательной установки пакета базовых моделей (Pre-flight Check)."""

    progress = Signal(int, str)
    model_done = Signal(str, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, models_to_install: List[Dict[str, Any]]):
        super().__init__()
        self.models_to_install = list(models_to_install)
        self._cancel_event = threading.Event()
        self.last_error_summary: str = ""
        self.last_error_log: str = ""
        self.installed_keys: List[str] = []

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        if not self.models_to_install:
            self.progress.emit(100, "Все базовые модели уже установлены.")
            self.finished_ok.emit("Все базовые модели уже установлены на диске.")
            return

        total_weight = float(sum(max(50, int(m.get("size_mb", 100))) for m in self.models_to_install))
        done_weight = 0.0
        total_count = len(self.models_to_install)
        current_key = ""

        try:
            for idx, item in enumerate(self.models_to_install, start=1):
                if self._cancel_event.is_set():
                    msg = (
                        f"Установка остановлена пользователем "
                        f"(установлено моделей: {len(self.installed_keys)} из {total_count})."
                    )
                    self.progress.emit(int(min(99, round((done_weight / total_weight) * 100))), msg)
                    self.finished_ok.emit(msg)
                    return

                current_key = str(item.get("key", ""))
                w_size = str(item.get("whisper_size", "") or "small")
                display_name = str(item.get("name", current_key))
                item_weight = float(max(50, int(item.get("size_mb", 100))))

                start_pct = int(min(99, round((done_weight / total_weight) * 100)))
                self.progress.emit(start_pct, f"[{idx}/{total_count}] Подготовка: {display_name}...")

                def _cb(m_text: str, i=idx, base_w=done_weight, cur_w=item_weight) -> None:
                    mid_pct = int(min(99, round(((base_w + cur_w * 0.35) / total_weight) * 100)))
                    self.progress.emit(mid_pct, f"[{i}/{total_count}] {m_text}")

                res_msg = ModelAndVRAMManager.download_model(
                    model_key=current_key,
                    whisper_size=w_size,
                    progress_callback=_cb,
                )
                self.installed_keys.append(current_key)
                done_weight += item_weight
                end_pct = int(min(100, round((done_weight / total_weight) * 100)))
                self.model_done.emit(current_key, res_msg)
                self.progress.emit(end_pct, f"[{idx}/{total_count}] Готово: {display_name}")

            summary_ok = f"Базовый пакет моделей успешно установлен ({len(self.installed_keys)} из {total_count})."
            self.progress.emit(100, summary_ok)
            self.finished_ok.emit(summary_ok)
        except Exception as exc:
            summary, full_log = format_exception_report(
                f"Установка базового пакета моделей (сбой на {current_key or 'инициализации'})",
                exc,
            )
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)


class ModelActionWorker(QThread):
    """Фоновый воркер для загрузки, выгрузки и удаления моделей без зависания GUI."""

    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        action: str,
        model_key: str,
        synthesizer: Optional[Any] = None,
        asr_engine: Optional[Any] = None,
    ):
        super().__init__()
        self.action = action
        self.model_key = model_key
        self.synthesizer = synthesizer
        self.asr_engine = asr_engine
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

    def run(self) -> None:
        try:
            if self.action == "load":
                msg = ModelAndVRAMManager.load_specific_model(
                    self.model_key,
                    synthesizer=self.synthesizer,
                    asr_engine=self.asr_engine,
                )
            elif self.action == "unload":
                msg = ModelAndVRAMManager.unload_specific_model(
                    self.model_key,
                    synthesizer=self.synthesizer,
                    asr_engine=self.asr_engine,
                )
            elif self.action == "delete":
                msg = ModelAndVRAMManager.delete_model_from_disk(
                    self.model_key,
                    synthesizer=self.synthesizer,
                    asr_engine=self.asr_engine,
                )
            else:
                raise ValueError(f"Неизвестное действие над моделью: {self.action}")
            self.finished_ok.emit(msg)
        except Exception as exc:
            action_titles = {
                "load": "Загрузка модели в память (VRAM)",
                "unload": "Выгрузка модели из памяти",
                "delete": "Удаление модели с диска",
            }
            ctx = f"{action_titles.get(self.action, 'Операция с моделью')}: {self.model_key}"
            summary, full_log = format_exception_report(ctx, exc)
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)
