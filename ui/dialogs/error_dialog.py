import platform
import traceback
from datetime import datetime
from typing import Optional
import torch
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QVBoxLayout, QWidget
)
from config import APP_VERSION, DATA_DIR
from ui.icons import app_icon

LOG_FILE = DATA_DIR / "voiceclone_errors.log"


def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> tuple[str, str]:
    if not tb_str:
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    raw_msg = str(exc).strip() or exc.__class__.__name__
    low = raw_msg.lower()

    if "out of memory" in low or isinstance(exc, torch.cuda.OutOfMemoryError):
        summary = (
            "Недостаточно видеопамяти (CUDA Out of Memory).\n"
            "Решение: нажмите «Очистить VRAM» в верхней панели, уменьшите параметр NFE (до 16) "
            "или выберите меньшую модель Whisper."
        )
    elif "localentrynotfounderror" in low or "connection" in low or "huggingface" in low or "timed out" in low:
        summary = (
            "Ошибка скачивания или доступа к файлам нейросети.\n"
            "Решение: проверьте подключение к интернету и перекачайте модель во вкладке «Модели и память»."
        )
    elif "safetensors" in low or "unexpected eof" in low or "archive" in low:
        summary = (
            "Файл весов модели повреждён (скачан не полностью).\n"
            "Решение: удалите модель во вкладке «Модели и память» и скачайте её заново."
        )
    elif "permissionerror" in low or "used by another process" in low:
        summary = (
            "Файл занят другим процессом (например, открыт в плеере или проводнике).\n"
            "Решение: остановите воспроизведение в нижнем плеере и повторите попытку."
        )
    else:
        summary = f"{exc.__class__.__name__}: {raw_msg}"

    vram_info = "CPU"
    if torch.cuda.is_available():
        try:
            dev = torch.cuda.get_device_name(0)
            alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            vram_info = f"{dev} ({alloc:.2f} / {total:.1f} GB)"
        except Exception:
            vram_info = "CUDA (Error reading stats)"

    full_report = (
        f"=== VoiceClone Studio {APP_VERSION} Error Report ===\n"
        f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Context: {context_title}\n"
        f"OS: {platform.platform()} | Python: {platform.python_version()} | PyTorch: {torch.__version__}\n"
        f"Device/VRAM: {vram_info}\n"
        f"Exception: {exc.__class__.__name__}: {raw_msg}\n"
        f"----------------------------------------\n"
        f"{tb_str}\n"
    )

    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(full_report + "\n")
    except Exception:
        pass

    return summary, full_report


class ErrorReportDialog(QDialog):
    def __init__(
        self,
        title: str,
        short_summary: str,
        full_log: str,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(580)
        self.full_log = full_log

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        lbl_head = QLabel(f"<b>Что произошло:</b><br>{short_summary.replace(chr(10), '<br>')}")
        lbl_head.setWordWrap(True)
        lbl_head.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lbl_head.setStyleSheet(
            "background-color: #231418; border: 1px solid #8c3a42; border-radius: 8px; padding: 10px; color: #f1949b;"
        )
        layout.addWidget(lbl_head)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setPlainText(full_log)
        self.log_edit.setMinimumHeight(220)
        self.log_edit.setStyleSheet("font-family: 'Consolas', 'Courier New', monospace; font-size: 12px;")
        self.log_edit.setVisible(False)
        layout.addWidget(self.log_edit)

        btn_row = QHBoxLayout()
        self.btn_toggle_log = QPushButton(app_icon("search"), "Показать подробный лог (Traceback)")
        self.btn_toggle_log.clicked.connect(self._toggle_log)
        btn_row.addWidget(self.btn_toggle_log)

        self.btn_copy = QPushButton(app_icon("copy", "#ffffff"), "Скопировать лог ошибки")
        self.btn_copy.setObjectName("primaryBtn")
        self.btn_copy.clicked.connect(self._copy_log)
        btn_row.addWidget(self.btn_copy)

        btn_row.addStretch()
        btn_close = QPushButton("Закрыть")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

    def _toggle_log(self) -> None:
        vis = not self.log_edit.isVisible()
        self.log_edit.setVisible(vis)
        self.btn_toggle_log.setText("Скрыть подробный лог" if vis else "Показать подробный лог (Traceback)")
        self.adjustSize()

    def _copy_log(self) -> None:
        QGuiApplication.clipboard().setText(self.full_log)
        self.btn_copy.setText("Скопировано в буфер!")