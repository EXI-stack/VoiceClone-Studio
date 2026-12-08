import traceback
from pathlib import Path
from typing import List, Tuple
from PySide6.QtCore import QThread, Signal

from core.trainer import VoiceTrainerPipeline

try:
    from ui.dialogs.error_dialog import format_exception_report
except ImportError:
    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


class DatasetPrepWorker(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(str, object)
    failed = Signal(str)

    def __init__(
        self,
        trainer: VoiceTrainerPipeline,
        profile_name: str,
        files: List[Path],
        apply_accents: bool,
        group_short_clips: bool = True,
        append_existing: bool = False,
        isolate_vocals: bool = False,
    ):
        super().__init__()
        self.trainer = trainer
        self.profile_name = profile_name
        self.files = files
        self.apply_accents = apply_accents
        self.group_short_clips = group_short_clips
        self.append_existing = append_existing
        self.isolate_vocals = isolate_vocals
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

    def run(self) -> None:
        try:
            ds_dir, items = self.trainer.prepare_dataset_from_files(
                profile_name=self.profile_name,
                audio_files=self.files,
                apply_accents=self.apply_accents,
                group_short_clips=self.group_short_clips,
                append_existing=self.append_existing,
                isolate_vocals=self.isolate_vocals,
                progress_callback=lambda c, t, m: self.progress.emit(c, t, m),
            )
            self.finished_ok.emit(str(ds_dir), items)
        except Exception as exc:
            summary, full_log = format_exception_report(
                f"Подготовка обучающего датасета («{self.profile_name}»)", exc
            )
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)