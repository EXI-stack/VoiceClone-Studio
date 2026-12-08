"""Векторные иконки приложения (рисуются кодом через QPainter, без эмодзи и внешних файлов).

Использование:
    from ui.icons import app_icon, set_btn_icon

    btn = QPushButton(app_icon("rocket"), "Запустить")
    set_btn_icon(btn, "trash")          # заменить иконку у существующей кнопки
    lbl.setPixmap(app_icon("mic", "#4c8dff", 22).pixmap(22, 22))

Все иконки рисуются линиями на сетке 24x24 (стиль outline, скруглённые концы),
поэтому чётко выглядят при любом масштабе и любом цвете.
"""

from functools import lru_cache
from typing import Callable, Dict, Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

# Базовые цвета иконок (совпадают с палитрой ui/theme.py)
ICON_DEFAULT = "#9aa7b8"
ICON_ACCENT = "#4c8dff"
ICON_SUCCESS = "#2fbf8f"
ICON_DANGER = "#f06a7a"
ICON_WARNING = "#f0a13c"
ICON_WHITE = "#ffffff"


def _base_pen(color: QColor) -> QPen:
    pen = QPen(color)
    pen.setWidthF(1.9)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


# ---------------------------------------------------------------------------
# Отдельные иконки. Каждая функция получает QPainter, настроенный на
# координатное пространство 0..24 по обеим осям (transform уже применён).
# ---------------------------------------------------------------------------

def _draw_mic(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(9, 2.5, 6, 11), 3, 3)
    path = QPainterPath()
    path.moveTo(5.5, 11)
    path.arcTo(QRectF(5.5, 8, 13, 9), 180, 180)
    p.drawPath(path)
    p.drawLine(QPointF(12, 17), QPointF(12, 21))
    p.drawLine(QPointF(8.5, 21), QPointF(15.5, 21))


def _draw_speaker(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(4, 9)
    path.lineTo(8, 9)
    path.lineTo(13, 4.5)
    path.lineTo(13, 19.5)
    path.lineTo(8, 15)
    path.lineTo(4, 15)
    path.closeSubpath()
    p.drawPath(path)
    p.drawArc(QRectF(14.5, 8.5, 5, 7), -70 * 16, 140 * 16)
    p.drawArc(QRectF(14.5, 5.5, 9, 13), -60 * 16, 120 * 16)


def _draw_waveform(p: QPainter) -> None:
    for x, h in ((3.5, 6), (7.5, 11), (11.5, 16), (15.5, 9), (19.5, 12)):
        p.drawLine(QPointF(x, 12 - h / 2), QPointF(x, 12 + h / 2))


def _draw_gamepad(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(7, 7)
    path.lineTo(17, 7)
    path.arcTo(QRectF(14, 7, 6.5, 11), 90, -180)
    path.lineTo(17.4, 18)
    path.arcTo(QRectF(13.4, 13.5, 5.5, 5.5), 0, -90)
    path.lineTo(9.1, 19)
    path.arcTo(QRectF(5.1, 13.5, 5.5, 5.5), -90, -90)
    path.lineTo(3.5, 17)
    path.arcTo(QRectF(3.5, 7, 6.5, 11), -90, -180)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(7, 11.2), QPointF(10.4, 11.2))
    p.drawLine(QPointF(8.7, 9.5), QPointF(8.7, 12.9))
    p.drawPoint(QPointF(16.2, 10.2))
    p.drawPoint(QPointF(17.6, 12.2))


def _draw_book(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 6)
    path.cubicTo(QPointF(9.5, 4.2), QPointF(6.5, 4.2), QPointF(4, 5.2))
    path.lineTo(4, 18.5)
    path.cubicTo(QPointF(6.5, 17.5), QPointF(9.5, 17.5), QPointF(12, 19.3))
    path.cubicTo(QPointF(14.5, 17.5), QPointF(17.5, 17.5), QPointF(20, 18.5))
    path.lineTo(20, 5.2)
    path.cubicTo(QPointF(17.5, 4.2), QPointF(14.5, 4.2), QPointF(12, 6))
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(12, 6), QPointF(12, 19.3))


def _draw_cpu(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(6.5, 6.5, 11, 11), 2, 2)
    p.drawRoundedRect(QRectF(10, 10, 4, 4), 1, 1)
    for t in (9, 12, 15):
        p.drawLine(QPointF(t, 3), QPointF(t, 6.5))
        p.drawLine(QPointF(t, 17.5), QPointF(t, 21))
        p.drawLine(QPointF(3, t), QPointF(6.5, t))
        p.drawLine(QPointF(17.5, t), QPointF(21, t))


def _draw_plug(p: QPainter) -> None:
    p.drawLine(QPointF(9, 2.5), QPointF(9, 7))
    p.drawLine(QPointF(15, 2.5), QPointF(15, 7))
    path = QPainterPath()
    path.moveTo(6.5, 7)
    path.lineTo(17.5, 7)
    path.lineTo(17.5, 11)
    path.arcTo(QRectF(6.5, 7.5, 11, 9), 0, -180)
    path.lineTo(6.5, 7)
    p.drawPath(path)
    p.drawLine(QPointF(12, 16.2), QPointF(12, 21.5))


def _draw_broom(p: QPainter) -> None:
    p.drawLine(QPointF(15.5, 2.5), QPointF(9.5, 11.5))
    path = QPainterPath()
    path.moveTo(9.5, 11.5)
    path.cubicTo(QPointF(6.5, 12.5), QPointF(4.5, 15), QPointF(3.5, 20.5))
    path.cubicTo(QPointF(8.5, 21.5), QPointF(12, 19), QPointF(12.8, 14.8))
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(5.6, 17.2), QPointF(10.6, 13.4))


def _draw_tasks(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(4, 3, 16, 18), 2.5, 2.5)
    p.drawLine(QPointF(8, 8.2), QPointF(16.5, 8.2))
    p.drawLine(QPointF(8, 12.4), QPointF(16.5, 12.4))
    p.drawLine(QPointF(8, 16.6), QPointF(13.5, 16.6))


def _draw_check(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(5, 12.5)
    path.lineTo(10, 17.5)
    path.lineTo(19, 6.5)
    p.drawPath(path)


def _draw_check_circle(p: QPainter) -> None:
    p.drawEllipse(QRectF(3, 3, 18, 18))
    path = QPainterPath()
    path.moveTo(8, 12.4)
    path.lineTo(11, 15.4)
    path.lineTo(16.5, 8.8)
    p.drawPath(path)


def _draw_x_circle(p: QPainter) -> None:
    p.drawEllipse(QRectF(3, 3, 18, 18))
    p.drawLine(QPointF(9, 9), QPointF(15, 15))
    p.drawLine(QPointF(15, 9), QPointF(9, 15))


def _draw_alert(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 3.5)
    path.lineTo(21.5, 20)
    path.lineTo(2.5, 20)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(12, 9.5), QPointF(12, 14.5))
    p.drawPoint(QPointF(12, 17.2))


def _draw_bulb(p: QPainter) -> None:
    p.drawArc(QRectF(6.5, 3, 11, 11.5), -30 * 16, 240 * 16)
    p.drawLine(QPointF(8.6, 12.8), QPointF(9.5, 15.5))
    p.drawLine(QPointF(15.4, 12.8), QPointF(14.5, 15.5))
    p.drawLine(QPointF(9.5, 15.5), QPointF(14.5, 15.5))
    p.drawLine(QPointF(10, 18.5), QPointF(14, 18.5))
    p.drawLine(QPointF(10.8, 21), QPointF(13.2, 21))


def _draw_folder(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(3, 6.5)
    path.lineTo(10, 6.5)
    path.lineTo(12, 9)
    path.lineTo(21, 9)
    path.lineTo(21, 19)
    path.lineTo(3, 19)
    path.closeSubpath()
    p.drawPath(path)


def _draw_folder_open(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(3, 6.5)
    path.lineTo(10, 6.5)
    path.lineTo(12, 9)
    path.lineTo(19.5, 9)
    path.lineTo(19.5, 11.5)
    p.drawPath(path)
    path2 = QPainterPath()
    path2.moveTo(3, 19)
    path2.lineTo(3, 6.5)
    path2.moveTo(3, 19)
    path2.lineTo(5.6, 11.5)
    path2.lineTo(21.5, 11.5)
    path2.lineTo(18.9, 19)
    path2.closeSubpath()
    p.drawPath(path2)


def _draw_file(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(6, 3)
    path.lineTo(14, 3)
    path.lineTo(18.5, 7.5)
    path.lineTo(18.5, 21)
    path.lineTo(6, 21)
    path.closeSubpath()
    p.drawPath(path)
    path2 = QPainterPath()
    path2.moveTo(14, 3)
    path2.lineTo(14, 7.5)
    path2.lineTo(18.5, 7.5)
    p.drawPath(path2)


def _draw_clipboard(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(5, 4.5, 14, 17), 2, 2)
    p.drawRoundedRect(QRectF(9, 2.5, 6, 4), 1.5, 1.5)
    p.drawLine(QPointF(8.5, 11), QPointF(15.5, 11))
    p.drawLine(QPointF(8.5, 14.5), QPointF(15.5, 14.5))


def _draw_trash(p: QPainter) -> None:
    p.drawLine(QPointF(4, 6.5), QPointF(20, 6.5))
    path0 = QPainterPath()
    path0.moveTo(9.5, 6.5)
    path0.lineTo(9.5, 4)
    path0.lineTo(14.5, 4)
    path0.lineTo(14.5, 6.5)
    p.drawPath(path0)
    path = QPainterPath()
    path.moveTo(6, 6.5)
    path.lineTo(7, 20.5)
    path.lineTo(17, 20.5)
    path.lineTo(18, 6.5)
    p.drawPath(path)
    p.drawLine(QPointF(10.2, 10), QPointF(10.7, 17))
    p.drawLine(QPointF(13.8, 10), QPointF(13.3, 17))


def _draw_save(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(4, 4)
    path.lineTo(16.5, 4)
    path.lineTo(20, 7.5)
    path.lineTo(20, 20)
    path.lineTo(4, 20)
    path.closeSubpath()
    p.drawPath(path)
    p.drawRect(QRectF(8, 4, 8, 5.5))
    p.drawRect(QRectF(7.5, 13, 9, 7))


def _draw_download(p: QPainter) -> None:
    p.drawLine(QPointF(12, 3.5), QPointF(12, 14.5))
    path = QPainterPath()
    path.moveTo(6.5, 9.5)
    path.lineTo(12, 15)
    path.lineTo(17.5, 9.5)
    p.drawPath(path)
    p.drawLine(QPointF(4.5, 20), QPointF(19.5, 20))


def _draw_upload(p: QPainter) -> None:
    p.drawLine(QPointF(12, 14.5), QPointF(12, 3.5))
    path = QPainterPath()
    path.moveTo(6.5, 9)
    path.lineTo(12, 3.5)
    path.lineTo(17.5, 9)
    p.drawPath(path)
    p.drawLine(QPointF(4.5, 20), QPointF(19.5, 20))


def _draw_eject(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 5)
    path.lineTo(20, 14)
    path.lineTo(4, 14)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(5, 18.5), QPointF(19, 18.5))


def _draw_refresh(p: QPainter) -> None:
    p.drawArc(QRectF(4.5, 4.5, 15, 15), 20 * 16, 300 * 16)
    path = QPainterPath()
    path.moveTo(19.8, 3.5)
    path.lineTo(19.6, 8.6)
    path.lineTo(14.7, 7.4)
    p.drawPath(path)


def _draw_search(p: QPainter) -> None:
    p.drawEllipse(QRectF(4, 4, 12, 12))
    p.drawLine(QPointF(14.8, 14.8), QPointF(20.5, 20.5))


def _draw_plus(p: QPainter) -> None:
    p.drawLine(QPointF(12, 5), QPointF(12, 19))
    p.drawLine(QPointF(5, 12), QPointF(19, 12))


def _draw_scissors(p: QPainter) -> None:
    p.drawEllipse(QRectF(3.5, 14.5, 5.5, 5.5))
    p.drawEllipse(QRectF(3.5, 3.5, 5.5, 5.5))
    p.drawLine(QPointF(8.2, 7.2), QPointF(20, 17.5))
    p.drawLine(QPointF(8.2, 16.8), QPointF(20, 6.5))


def _draw_dice(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(4, 4, 16, 16), 3.5, 3.5)
    p.drawPoint(QPointF(8.6, 8.6))
    p.drawPoint(QPointF(15.4, 8.6))
    p.drawPoint(QPointF(12, 12))
    p.drawPoint(QPointF(8.6, 15.4))
    p.drawPoint(QPointF(15.4, 15.4))


def _draw_target(p: QPainter) -> None:
    p.drawEllipse(QRectF(3, 3, 18, 18))
    p.drawEllipse(QRectF(7.2, 7.2, 9.6, 9.6))
    p.drawPoint(QPointF(12, 12))


def _draw_masks(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(3.5, 4.5)
    path.lineTo(13.5, 4.5)
    path.lineTo(13.5, 11.5)
    path.cubicTo(QPointF(13.5, 15.5), QPointF(10.8, 17.5), QPointF(8.5, 17.5))
    path.cubicTo(QPointF(6.2, 17.5), QPointF(3.5, 15.5), QPointF(3.5, 11.5))
    path.closeSubpath()
    p.drawPath(path)
    p.drawPoint(QPointF(6.8, 8.6))
    p.drawPoint(QPointF(10.2, 8.6))
    p.drawArc(QRectF(6, 10.5, 5, 4), 200 * 16, 140 * 16)
    path2 = QPainterPath()
    path2.moveTo(15, 7)
    path2.lineTo(20.5, 7)
    path2.lineTo(20.5, 13)
    path2.cubicTo(QPointF(20.5, 16.5), QPointF(18.3, 18.3), QPointF(16.4, 18.3))
    p.drawPath(path2)


def _draw_sparkles(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(10, 3.5)
    path.lineTo(11.8, 8.2)
    path.lineTo(16.5, 10)
    path.lineTo(11.8, 11.8)
    path.lineTo(10, 16.5)
    path.lineTo(8.2, 11.8)
    path.lineTo(3.5, 10)
    path.lineTo(8.2, 8.2)
    path.closeSubpath()
    p.drawPath(path)
    path2 = QPainterPath()
    path2.moveTo(17.5, 14)
    path2.lineTo(18.6, 16.4)
    path2.lineTo(21, 17.5)
    path2.lineTo(18.6, 18.6)
    path2.lineTo(17.5, 21)
    path2.lineTo(16.4, 18.6)
    path2.lineTo(14, 17.5)
    path2.lineTo(16.4, 16.4)
    path2.closeSubpath()
    p.drawPath(path2)


def _draw_type(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(4, 19)
    path.lineTo(9.5, 5)
    path.lineTo(15, 19)
    p.drawPath(path)
    p.drawLine(QPointF(6.2, 14.2), QPointF(12.8, 14.2))
    p.drawLine(QPointF(17, 19), QPointF(17, 11))
    p.drawArc(QRectF(16.9, 11, 4.6, 4), -90 * 16, 180 * 16)
    p.drawArc(QRectF(16.9, 15, 4.6, 4), -90 * 16, 180 * 16)


def _draw_hash(p: QPainter) -> None:
    p.drawLine(QPointF(9.5, 4), QPointF(7.5, 20))
    p.drawLine(QPointF(16.5, 4), QPointF(14.5, 20))
    p.drawLine(QPointF(5, 9), QPointF(20, 9))
    p.drawLine(QPointF(4, 15), QPointF(19, 15))


def _draw_user(p: QPainter) -> None:
    p.drawEllipse(QRectF(8.2, 3.5, 7.6, 7.6))
    path = QPainterPath()
    path.moveTo(4.5, 20.5)
    path.cubicTo(QPointF(4.5, 15), QPointF(8, 13.2), QPointF(12, 13.2))
    path.cubicTo(QPointF(16, 13.2), QPointF(19.5, 15), QPointF(19.5, 20.5))
    p.drawPath(path)


def _draw_star(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 3.5)
    path.lineTo(14.4, 8.9)
    path.lineTo(20.3, 9.5)
    path.lineTo(15.9, 13.4)
    path.lineTo(17.2, 19.3)
    path.lineTo(12, 16.2)
    path.lineTo(6.8, 19.3)
    path.lineTo(8.1, 13.4)
    path.lineTo(3.7, 9.5)
    path.lineTo(9.6, 8.9)
    path.closeSubpath()
    p.drawPath(path)


def _draw_play(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(7.5, 5)
    path.lineTo(18.5, 12)
    path.lineTo(7.5, 19)
    path.closeSubpath()
    p.drawPath(path)


def _draw_stop(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(6, 6, 12, 12), 2, 2)


def _draw_pause(p: QPainter) -> None:
    p.drawLine(QPointF(9, 5.5), QPointF(9, 18.5))
    p.drawLine(QPointF(15, 5.5), QPointF(15, 18.5))


def _draw_record(p: QPainter) -> None:
    p.drawEllipse(QRectF(6, 6, 12, 12))


def _draw_box(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 3)
    path.lineTo(20.5, 7.5)
    path.lineTo(20.5, 16.5)
    path.lineTo(12, 21)
    path.lineTo(3.5, 16.5)
    path.lineTo(3.5, 7.5)
    path.closeSubpath()
    p.drawPath(path)
    path2 = QPainterPath()
    path2.moveTo(3.5, 7.5)
    path2.lineTo(12, 12)
    path2.lineTo(20.5, 7.5)
    p.drawPath(path2)
    p.drawLine(QPointF(12, 12), QPointF(12, 21))


def _draw_sliders(p: QPainter) -> None:
    for y, x in ((7, 15), (12, 8.5), (17, 14)):
        p.drawLine(QPointF(3.5, y), QPointF(20.5, y))
        p.drawEllipse(QRectF(x - 2.1, y - 2.1, 4.2, 4.2))


def _draw_settings(p: QPainter) -> None:
    p.drawEllipse(QRectF(9.3, 9.3, 5.4, 5.4))
    path = QPainterPath()
    for i in range(8):
        import math

        a = math.radians(i * 45)
        x1 = 12 + 6.2 * math.cos(a)
        y1 = 12 + 6.2 * math.sin(a)
        x2 = 12 + 8.8 * math.cos(a)
        y2 = 12 + 8.8 * math.sin(a)
        path.moveTo(x1, y1)
        path.lineTo(x2, y2)
    p.drawPath(path)
    p.drawEllipse(QRectF(6.8, 6.8, 10.4, 10.4))


def _draw_rocket(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 2.8)
    path.cubicTo(QPointF(16.5, 6), QPointF(16.5, 12), QPointF(14.5, 16.5))
    path.lineTo(9.5, 16.5)
    path.cubicTo(QPointF(7.5, 12), QPointF(7.5, 6), QPointF(12, 2.8))
    path.closeSubpath()
    p.drawPath(path)
    p.drawEllipse(QRectF(10.3, 7.3, 3.4, 3.4))
    path2 = QPainterPath()
    path2.moveTo(9.5, 16.5)
    path2.lineTo(6, 19.5)
    path2.lineTo(8.6, 13.8)
    path2.moveTo(14.5, 16.5)
    path2.lineTo(18, 19.5)
    path2.lineTo(15.4, 13.8)
    p.drawPath(path2)
    p.drawLine(QPointF(10.6, 19.5), QPointF(13.4, 19.5))


def _draw_music(p: QPainter) -> None:
    p.drawEllipse(QRectF(4, 15.5, 5.5, 4.6))
    p.drawEllipse(QRectF(14, 13.5, 5.5, 4.6))
    p.drawLine(QPointF(9.5, 17.5), QPointF(9.5, 6))
    p.drawLine(QPointF(19.5, 15.5), QPointF(19.5, 4))
    p.drawLine(QPointF(9.5, 6), QPointF(19.5, 4))


def _draw_clapper(p: QPainter) -> None:
    p.drawRect(QRectF(3.5, 9.5, 17, 10.5))
    path = QPainterPath()
    path.moveTo(3.5, 9.5)
    path.lineTo(3.5, 6)
    path.lineTo(20.5, 3.6)
    path.lineTo(20.5, 7.2)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(7.6, 5.5), QPointF(6.2, 9.3))
    p.drawLine(QPointF(12, 4.9), QPointF(10.6, 8.7))
    p.drawLine(QPointF(16.4, 4.3), QPointF(15, 8.1))


def _draw_cap(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 4.5)
    path.lineTo(21.5, 9)
    path.lineTo(12, 13.5)
    path.lineTo(2.5, 9)
    path.closeSubpath()
    p.drawPath(path)
    path2 = QPainterPath()
    path2.moveTo(7, 11.2)
    path2.lineTo(7, 15.5)
    path2.cubicTo(QPointF(7, 17.5), QPointF(17, 17.5), QPointF(17, 15.5))
    path2.lineTo(17, 11.2)
    p.drawPath(path2)
    p.drawLine(QPointF(21.5, 9), QPointF(21.5, 14.5))


def _draw_logout(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(14, 4)
    path.lineTo(6, 4)
    path.lineTo(6, 20)
    path.lineTo(14, 20)
    p.drawPath(path)
    p.drawLine(QPointF(10.5, 12), QPointF(21, 12))
    path2 = QPainterPath()
    path2.moveTo(17.5, 8.5)
    path2.lineTo(21, 12)
    path2.lineTo(17.5, 15.5)
    p.drawPath(path2)


def _draw_arrow_left(p: QPainter) -> None:
    p.drawLine(QPointF(20, 12), QPointF(4.5, 12))
    path = QPainterPath()
    path.moveTo(10, 6)
    path.lineTo(4.5, 12)
    path.lineTo(10, 18)
    p.drawPath(path)


def _draw_arrow_right(p: QPainter) -> None:
    p.drawLine(QPointF(4, 12), QPointF(19.5, 12))
    path = QPainterPath()
    path.moveTo(14, 6)
    path.lineTo(19.5, 12)
    path.lineTo(14, 18)
    p.drawPath(path)


def _draw_chevron_up(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(5.5, 15)
    path.lineTo(12, 8.5)
    path.lineTo(18.5, 15)
    p.drawPath(path)


def _draw_chevron_right(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(9, 5.5)
    path.lineTo(15.5, 12)
    path.lineTo(9, 18.5)
    p.drawPath(path)


def _draw_chevron_down(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(5.5, 9)
    path.lineTo(12, 15.5)
    path.lineTo(18.5, 9)
    p.drawPath(path)


def _draw_clock(p: QPainter) -> None:
    p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
    p.drawLine(QPointF(12, 7), QPointF(12, 12))
    p.drawLine(QPointF(12, 12), QPointF(16, 14))


def _draw_zap(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(13.5, 2.8)
    path.lineTo(5.5, 13.2)
    path.lineTo(11, 13.2)
    path.lineTo(10.5, 21.2)
    path.lineTo(18.5, 10.8)
    path.lineTo(13, 10.8)
    path.closeSubpath()
    p.drawPath(path)


def _draw_copy(p: QPainter) -> None:
    p.drawRect(QRectF(8.5, 8.5, 11.5, 12))
    path = QPainterPath()
    path.moveTo(5.5, 15.5)
    path.lineTo(4, 15.5)
    path.lineTo(4, 3.5)
    path.lineTo(14.5, 3.5)
    path.lineTo(14.5, 5.5)
    p.drawPath(path)


def _draw_history(p: QPainter) -> None:
    p.drawArc(QRectF(4, 4, 16, 16), 30 * 16, 310 * 16)
    path = QPainterPath()
    path.moveTo(4.6, 3.2)
    path.lineTo(4.3, 8.3)
    path.lineTo(9.2, 7.2)
    p.drawPath(path)
    p.drawLine(QPointF(12, 8), QPointF(12, 12.4))
    p.drawLine(QPointF(12, 12.4), QPointF(15.4, 14.2))


def _draw_heart(p: QPainter) -> None:
    path = QPainterPath()
    path.moveTo(12, 20)
    path.cubicTo(QPointF(4, 14.5), QPointF(3.5, 9.5), QPointF(6.8, 6.8))
    path.cubicTo(QPointF(9.2, 5), QPointF(12, 7.2), QPointF(12, 9))
    path.cubicTo(QPointF(12, 7.2), QPointF(14.8, 5), QPointF(17.2, 6.8))
    path.cubicTo(QPointF(20.5, 9.5), QPointF(20, 14.5), QPointF(12, 20))
    path.closeSubpath()
    p.drawPath(path)


_DRAWERS: Dict[str, Callable[[QPainter], None]] = {
    "mic": _draw_mic,
    "speaker": _draw_speaker,
    "waveform": _draw_waveform,
    "gamepad": _draw_gamepad,
    "book": _draw_book,
    "cpu": _draw_cpu,
    "plug": _draw_plug,
    "broom": _draw_broom,
    "tasks": _draw_tasks,
    "check": _draw_check,
    "check_circle": _draw_check_circle,
    "x_circle": _draw_x_circle,
    "alert": _draw_alert,
    "bulb": _draw_bulb,
    "folder": _draw_folder,
    "folder_open": _draw_folder_open,
    "file": _draw_file,
    "clipboard": _draw_clipboard,
    "trash": _draw_trash,
    "save": _draw_save,
    "download": _draw_download,
    "upload": _draw_upload,
    "eject": _draw_eject,
    "refresh": _draw_refresh,
    "search": _draw_search,
    "plus": _draw_plus,
    "scissors": _draw_scissors,
    "dice": _draw_dice,
    "target": _draw_target,
    "masks": _draw_masks,
    "sparkles": _draw_sparkles,
    "type": _draw_type,
    "hash": _draw_hash,
    "user": _draw_user,
    "star": _draw_star,
    "play": _draw_play,
    "stop": _draw_stop,
    "pause": _draw_pause,
    "record": _draw_record,
    "box": _draw_box,
    "sliders": _draw_sliders,
    "settings": _draw_settings,
    "rocket": _draw_rocket,
    "music": _draw_music,
    "clapper": _draw_clapper,
    "cap": _draw_cap,
    "logout": _draw_logout,
    "arrow_left": _draw_arrow_left,
    "arrow_right": _draw_arrow_right,
    "chevron_up": _draw_chevron_up,
    "chevron_down": _draw_chevron_down,
    "chevron_right": _draw_chevron_right,
    "clock": _draw_clock,
    "zap": _draw_zap,
    "copy": _draw_copy,
    "history": _draw_history,
    "heart": _draw_heart,
}


def available_icons() -> list[str]:
    return sorted(_DRAWERS.keys())


def render_pixmap(name: str, color: str = ICON_DEFAULT, size: int = 16) -> QPixmap:
    """Рендерит иконку в QPixmap с учётом devicePixelRatio."""
    drawer = _DRAWERS.get(name)
    if drawer is None:
        drawer = _draw_alert

    dpr = 2.0
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    # QPainter работает в логических координатах (devicePixelRatio учитывается сам),
    # поэтому масштабируем сетку 24x24 ровно в `size` логических пикселей.
    scale = size / 24.0
    painter.scale(scale, scale)
    painter.setPen(_base_pen(QColor(color)))
    painter.setBrush(Qt.NoBrush)
    drawer(painter)
    painter.end()
    return pm


@lru_cache(maxsize=512)
def _cached_icon(name: str, color: str, size: int) -> QIcon:
    return QIcon(render_pixmap(name, color, size))


def app_icon(name: str, color: str = ICON_DEFAULT, size: int = 16) -> QIcon:
    """Возвращает QIcon векторной иконки по имени (см. available_icons())."""
    return _cached_icon(name, color, size)


def set_btn_icon(btn, name: str, color: str = ICON_DEFAULT, size: int = 16) -> None:
    """Ставит/меняет векторную иконку на существующей кнопке."""
    from PySide6.QtCore import QSize

    btn.setIcon(app_icon(name, color, size))
    btn.setIconSize(QSize(size, size))
