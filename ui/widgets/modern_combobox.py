from typing import Optional
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QListView, QWidget


class ModernComboBox(QComboBox):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        list_view = QListView(self)
        list_view.setSpacing(2)
        list_view.setUniformItemSizes(True)
        self.setView(list_view)
        self.setCursor(Qt.PointingHandCursor)
        self._popup_open = False

    def showPopup(self) -> None:
        self._popup_open = True
        self.update()
        QComboBox.showPopup(self)

    def hidePopup(self) -> None:
        self._popup_open = False
        self.update()
        QComboBox.hidePopup(self)

    def wheelEvent(self, event) -> None:
        if self._popup_open:
            QComboBox.wheelEvent(self, event)
        else:
            event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:
        QComboBox.paintEvent(self, event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        w = self.width()
        h = self.height()
        cx = w - 18.0
        cy = h / 2.0

        sep_pen = QPen(QColor("#242e3b"), 1.0)
        painter.setPen(sep_pen)
        painter.drawLine(int(w - 34), 7, int(w - 34), int(h - 7))

        arrow_color = QColor("#4c8dff") if (self._popup_open or self.underMouse()) else QColor("#8d97a5")
        pen = QPen(arrow_color, 2.0)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        size = 4.5
        if self._popup_open:
            points = QPolygonF(
                [
                    QPointF(cx - size, cy + size * 0.5),
                    QPointF(cx, cy - size * 0.6),
                    QPointF(cx + size, cy + size * 0.5),
                ]
            )
        else:
            points = QPolygonF(
                [
                    QPointF(cx - size, cy - size * 0.4),
                    QPointF(cx, cy + size * 0.7),
                    QPointF(cx + size, cy - size * 0.4),
                ]
            )
        painter.drawPolyline(points)
        painter.end()