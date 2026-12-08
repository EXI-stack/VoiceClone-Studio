from pathlib import Path
from typing import Optional
import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from core.audio_processor import AudioPreprocessor


class WaveformWidget(QWidget):
    seek_requested = Signal(float)
    trim_changed = Signal(float, float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(54)
        self.setMaximumHeight(76)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(
            "Звуковая волна: кликните для перемотки.\n"
            "Потяните за оранжевые маркеры по краям, чтобы выделить участок для обрезки тишины или вдоха."
        )

        self._peaks: np.ndarray = np.zeros(240, dtype=np.float32)
        self._duration_sec: float = 0.0
        self._play_ratio: float = 0.0
        self._trim_start: float = 0.0
        self._trim_end: float = 1.0
        self._dragging_mode: Optional[str] = None
        self._current_file: Optional[Path] = None

    def load_file(self, file_path: Optional[Path]) -> float:
        self._current_file = file_path
        self._play_ratio = 0.0
        self._trim_start = 0.0
        self._trim_end = 1.0
        if not file_path or not file_path.exists():
            self._peaks = np.zeros(240, dtype=np.float32)
            self._duration_sec = 0.0
            self.update()
            return 0.0

        peaks, dur = AudioPreprocessor.compute_waveform_peaks(file_path, num_bins=260)
        self._peaks = peaks
        self._duration_sec = dur
        self.update()
        return dur

    def set_playback_ratio(self, ratio: float) -> None:
        self._play_ratio = max(0.0, min(1.0, float(ratio)))
        self.update()

    def get_trim_ratios(self) -> tuple[float, float]:
        return self._trim_start, self._trim_end

    def has_custom_trim(self) -> bool:
        return self._trim_start > 0.01 or self._trim_end < 0.99

    def reset_trim(self) -> None:
        self._trim_start = 0.0
        self._trim_end = 1.0
        self.trim_changed.emit(self._trim_start, self._trim_end)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.width() <= 10:
            return
        x = event.position().x()
        w = float(self.width())
        r = max(0.0, min(1.0, x / w))

        start_x = self._trim_start * w
        end_x = self._trim_end * w

        if abs(x - start_x) <= 10:
            self._dragging_mode = "start"
        elif abs(x - end_x) <= 10:
            self._dragging_mode = "end"
        else:
            self._dragging_mode = "seek"
            self._play_ratio = r
            self.seek_requested.emit(r)
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging_mode or self.width() <= 10:
            return
        r = max(0.0, min(1.0, event.position().x() / float(self.width())))
        if self._dragging_mode == "start":
            self._trim_start = min(r, self._trim_end - 0.05)
            self.trim_changed.emit(self._trim_start, self._trim_end)
        elif self._dragging_mode == "end":
            self._trim_end = max(r, self._trim_start + 0.05)
            self.trim_changed.emit(self._trim_start, self._trim_end)
        elif self._dragging_mode == "seek":
            self._play_ratio = r
            self.seek_requested.emit(r)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_mode = None

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        mid_y = h / 2.0

        painter.setPen(QPen(QColor("#232d3a"), 1.0))
        painter.setBrush(QColor("#0e1218"))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)

        start_x = self._trim_start * w
        end_x = self._trim_end * w
        if start_x > 1.0:
            painter.fillRect(QRectF(1.0, 1.0, start_x, h - 2.0), QColor(240, 161, 60, 40))
        if end_x < w - 1.0:
            painter.fillRect(QRectF(end_x, 1.0, w - end_x - 1.0, h - 2.0), QColor(240, 161, 60, 40))

        num_bins = len(self._peaks)
        if num_bins > 0 and np.max(self._peaks) > 0:
            bar_w = max(1.5, (w - 12.0) / float(num_bins))
            play_x = self._play_ratio * w

            for i, val in enumerate(self._peaks):
                bx = 6.0 + i * bar_w
                bar_h = max(3.0, float(val) * (h - 14.0))
                top_y = mid_y - bar_h / 2.0

                if bx < start_x or bx > end_x:
                    color = QColor("#232d3a")
                elif bx <= play_x:
                    color = QColor("#2fbf8f")
                else:
                    color = QColor("#4c8dff")

                painter.setPen(Qt.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(QRectF(bx, top_y, max(1.2, bar_w * 0.72), bar_h), 1.0, 1.0)
        else:
            painter.setPen(QColor("#5d6673"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Выберите или воспроизведите аудиофайл для просмотра волны")

        trim_pen = QPen(QColor("#f0a13c"), 2.0)
        painter.setPen(trim_pen)
        painter.drawLine(int(start_x), 2, int(start_x), int(h - 2))
        painter.drawLine(int(end_x), 2, int(end_x), int(h - 2))

        if self._duration_sec > 0:
            px = int(self._play_ratio * w)
            painter.setPen(QPen(QColor("#38bdf8"), 2.0))
            painter.drawLine(px, 2, px, int(h - 2))

        painter.end()