import os
import subprocess
import sys
import time
from pathlib import Path
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def safe_copy_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists() and src.resolve() == dst.resolve():
            return dst
    except Exception:
        pass

    try:
        dst.write_bytes(src.read_bytes())
        return dst
    except PermissionError:
        alt_dst = dst.parent / f"{dst.stem}_{int(time.time() * 1000)}{dst.suffix}"
        alt_dst.write_bytes(src.read_bytes())
        return alt_dst


def open_folder_in_explorer(folder_path: Path) -> None:
    folder_path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(folder_path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder_path)])
        else:
            subprocess.Popen(["xdg-open", str(folder_path)])
    except Exception:
        pass


def apply_fusion_dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#0c0f14"))
    palette.setColor(QPalette.WindowText, QColor("#e8ecf2"))
    palette.setColor(QPalette.Base, QColor("#0e1218"))
    palette.setColor(QPalette.AlternateBase, QColor("#131923"))
    palette.setColor(QPalette.ToolTipBase, QColor("#161d27"))
    palette.setColor(QPalette.ToolTipText, QColor("#e8ecf2"))
    palette.setColor(QPalette.Text, QColor("#e8ecf2"))
    palette.setColor(QPalette.Button, QColor("#1a212c"))
    palette.setColor(QPalette.ButtonText, QColor("#e8ecf2"))
    palette.setColor(QPalette.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.Highlight, QColor("#4c8dff"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.PlaceholderText, QColor("#5d6673"))
    app.setPalette(palette)


# ===========================================================================
# VoiceClone Studio — тема «Midnight Console» (v2.3)
# Почти чёрный фон, тонкие рамки, синий основной акцент, зелёный — успех.
# ===========================================================================

APP_STYLESHEET = """
QWidget {
    color: #e8ecf2;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 13px;
    outline: none;
}

QMainWindow, QDialog, QMessageBox, QInputDialog, QFileDialog, QMenu {
    background-color: #0c0f14;
}

QWidget#centralWidget,
QStackedWidget#pagesStack,
QScrollArea#pageScroll,
QWidget#pageViewport {
    background-color: #0c0f14;
    border: none;
}

QLabel, QCheckBox, QRadioButton, QSlider {
    background-color: transparent;
    border: none;
}

QSplitter {
    background-color: transparent;
}
QSplitter::handle {
    background-color: #1c2430;
    margin: 2px;
    border-radius: 2px;
}
QSplitter::handle:hover {
    background-color: #4c8dff;
}

QToolTip {
    background-color: #161d27;
    color: #e8ecf2;
    border: 1px solid #2f3b4a;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}

/* ---------- Верхняя панель и боковое меню ---------- */

QFrame#topBar {
    background-color: #10151c;
    border: 1px solid #1f2833;
    border-radius: 10px;
    padding: 3px 10px;
}

QFrame#sidebarFrame {
    background-color: #10151c;
    border: 1px solid #1f2833;
    border-radius: 12px;
}

QFrame#sidebarBrandCard {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 1,
        stop: 0 #12233d,
        stop: 0.55 #122b3a,
        stop: 1 #0f2f2a
    );
    border: 1px solid #23405c;
    border-radius: 10px;
}

/* ---------- Карточки и группы ---------- */

QGroupBox {
    background-color: #12161d;
    border: 1px solid #1f2833;
    border-radius: 12px;
    margin-top: 16px;
    padding: 18px 12px 12px 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 2px 4px;
    background-color: transparent;
    color: #8d97a5;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.4px;
}

QFrame#cardFrame {
    background-color: #161c25;
    border: 1px solid #242e3b;
    border-radius: 10px;
}

QFrame#highlightCard {
    background-color: #18202b;
    border: 1px solid #2c3a4c;
    border-radius: 10px;
}

/* ---------- Кнопки ---------- */

QPushButton {
    background-color: #1a212c;
    border: 1px solid #2a3542;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
    color: #e8ecf2;
}
QPushButton:hover {
    background-color: #212a37;
    border-color: #3a4a5e;
}
QPushButton:pressed {
    background-color: #151b24;
}
QPushButton:disabled {
    background-color: #12161d;
    color: #525c6a;
    border-color: #1d242e;
}

/* Компактные кнопки внутри ячеек таблиц (исправляет сплющивание текста) */
QTableWidget QPushButton {
    padding: 3px 10px;
    min-height: 24px;
    border-radius: 6px;
    font-size: 12px;
}

QPushButton#primaryBtn {
    background-color: #4c8dff;
    border: 1px solid #6aa2ff;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#primaryBtn:hover {
    background-color: #6aa2ff;
    border-color: #8db6ff;
}
QPushButton#primaryBtn:pressed {
    background-color: #3a76e8;
}
QPushButton#primaryBtn:disabled {
    background-color: #1b2534;
    border-color: #253145;
    color: #4d5f7d;
}

QPushButton#successBtn {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #4c8dff,
        stop: 1 #2fbf8f
    );
    border: 1px solid #5fd3ae;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#successBtn:hover {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #6aa2ff,
        stop: 1 #3fd3a3
    );
    border-color: #8ce8c8;
}
QPushButton#successBtn:pressed {
    background-color: #3a76e8;
}
QPushButton#successBtn:disabled {
    background-color: #151c26;
    border-color: #1f2833;
    color: #4d5866;
}

QPushButton#warningBtn {
    background-color: #b97408;
    border: 1px solid #e09c1f;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#warningBtn:hover {
    background-color: #e09c1f;
    border-color: #f0b23c;
}

QPushButton#dangerBtn {
    background-color: #26161a;
    border: 1px solid #8c3a42;
    color: #f1949b;
    font-weight: 600;
}
QPushButton#dangerBtn:hover {
    background-color: #b03a44;
    border-color: #d05561;
    color: #ffffff;
}
QPushButton#dangerBtn:disabled {
    background-color: #171215;
    border-color: #241a1d;
    color: #5d4a4e;
}

/* ---------- Навигация ---------- */

QPushButton#navBtn {
    text-align: left;
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid transparent;
    background-color: transparent;
    color: #8d97a5;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#navBtn:hover {
    background-color: #171e28;
    color: #e8ecf2;
}
QPushButton#navBtn[active="true"] {
    background-color: #1b2534;
    border: 1px solid #2c4265;
    color: #ffffff;
    font-weight: 700;
}

QPushButton#utilNavBtn {
    text-align: left;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid transparent;
    background-color: transparent;
    color: #6d7684;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#utilNavBtn:hover {
    background-color: #151c26;
    color: #d6dce4;
}
QPushButton#utilNavBtn[active="true"] {
    background-color: #18222e;
    border: 1px solid #2b3d55;
    color: #ffffff;
}

QPushButton#modeBtn {
    background-color: #10151c;
    border: 1px solid #242e3b;
    border-radius: 8px;
    padding: 7px 15px;
    color: #8d97a5;
    font-weight: 600;
}
QPushButton#modeBtn:hover {
    background-color: #1a212c;
    color: #e8ecf2;
}
QPushButton#modeBtn[active="true"] {
    background-color: #4c8dff;
    border: 1px solid #6aa2ff;
    color: #ffffff;
    font-weight: 700;
}

/* ---------- Поля ввода ---------- */

QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {
    background-color: #0e1218;
    border: 1px solid #242e3b;
    border-radius: 8px;
    padding: 6px 10px;
    color: #e8ecf2;
    selection-background-color: #4c8dff;
    selection-color: #ffffff;
}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #4c8dff;
    background-color: #0c1016;
}

/* ---------- Списки и таблицы ---------- */

QListWidget {
    background-color: #0f131a;
    border: 1px solid #212a36;
    border-radius: 8px;
    padding: 6px;
    color: #e8ecf2;
    outline: none;
}
QListWidget::item {
    background-color: #141a23;
    border: 1px solid #1f2833;
    padding: 9px 12px;
    border-radius: 8px;
    margin-bottom: 5px;
    color: #d6dce4;
}
QListWidget::item:hover {
    background-color: #1a212c;
    border-color: #2f3d4e;
    color: #ffffff;
}
QListWidget::item:selected {
    background-color: #1b2a42;
    border: 1px solid #4c8dff;
    color: #ffffff;
    font-weight: 600;
}

QTableWidget {
    background-color: #0f131a;
    alternate-background-color: #121821;
    border: 1px solid #212a36;
    border-radius: 8px;
    padding: 0px;
    color: #e8ecf2;
    selection-background-color: #1b2a42;
    selection-color: #ffffff;
    gridline-color: #1a222d;
    outline: none;
}
QTableWidget::item {
    padding: 5px 8px;
    border: none;
}
QTableCornerButton::section {
    background-color: #12161d;
    border: none;
}
QHeaderView {
    background-color: transparent;
    border: none;
}
QHeaderView::section {
    background-color: #12161d;
    color: #8d97a5;
    border: none;
    border-bottom: 1px solid #212a36;
    border-right: 1px solid #1a222d;
    padding: 6px 10px;
    min-height: 24px;
    font-weight: 600;
}

/* ---------- Выпадающие списки ---------- */

QComboBox {
    background-color: #12161d;
    border: 1px solid #283241;
    border-radius: 8px;
    padding: 6px 38px 6px 12px;
    color: #e8ecf2;
    font-weight: 500;
    min-height: 20px;
}
QComboBox:hover {
    background-color: #161d27;
    border-color: #3a4a5e;
}
QComboBox:focus, QComboBox:on {
    border: 1px solid #4c8dff;
    background-color: #131922;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 34px;
    border: none;
    background: transparent;
}
QComboBox::down-arrow {
    image: none;
    width: 0px;
    height: 0px;
}
QComboBox QAbstractItemView {
    background-color: #141a23;
    border: 1px solid #2f3d4e;
    border-radius: 8px;
    padding: 5px;
    outline: 0px;
    color: #e8ecf2;
    selection-background-color: #4c8dff;
    selection-color: #ffffff;
}
QComboBox QAbstractItemView::item {
    min-height: 28px;
    padding: 4px 10px;
    border-radius: 6px;
}

/* ---------- Прогресс, слайдеры, чекбоксы ---------- */

QProgressBar {
    border: 1px solid #212a36;
    border-radius: 8px;
    text-align: center;
    background-color: #0e1218;
    height: 20px;
    color: #ffffff;
    font-weight: 700;
}
QProgressBar::chunk {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #4c8dff,
        stop: 1 #2fbf8f
    );
    border-radius: 7px;
}

QSlider::groove:horizontal {
    border: none;
    height: 5px;
    background: #161d27;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4c8dff, stop:1 #38bdf8);
    border-radius: 2px;
}
QSlider::add-page:horizontal {
    background: #232d3a;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    border: 2px solid #4c8dff;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #38bdf8;
    border-color: #ffffff;
}

QCheckBox {
    spacing: 8px;
    color: #d6dce4;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 5px;
    border: 1px solid #34404f;
    background-color: #0e1218;
}
QCheckBox::indicator:hover {
    border-color: #4c8dff;
}
QCheckBox::indicator:checked {
    background-color: #4c8dff;
    border-color: #6aa2ff;
}

/* ---------- Вкладки ---------- */

QTabWidget::pane {
    border: 1px solid #212a36;
    border-radius: 10px;
    background-color: #12161d;
}
QTabBar::tab {
    background-color: #0f1319;
    border: 1px solid #1f2833;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    color: #8d97a5;
    font-weight: 600;
}
QTabBar::tab:hover {
    background-color: #171e28;
    color: #e8ecf2;
}
QTabBar::tab:selected {
    background-color: #4c8dff;
    border-color: #6aa2ff;
    color: #ffffff;
}

/* ---------- Меню ---------- */

QMenu {
    background-color: #141a23;
    border: 1px solid #2f3d4e;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item {
    padding: 6px 22px;
    border-radius: 6px;
    color: #d6dce4;
}
QMenu::item:selected {
    background-color: #4c8dff;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background: #212a36;
    margin: 4px 8px;
}

/* ---------- Скроллбары ---------- */

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px 1px 2px 1px;
}
QScrollBar::handle:vertical {
    background: #2a3542;
    min-height: 26px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #4c8dff;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
    background: none;
}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
}

QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 1px 2px 1px 2px;
}
QScrollBar::handle:horizontal {
    background: #2a3542;
    min-width: 26px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #4c8dff;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
    background: none;
}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: transparent;
}

/* ---------- Smart Accent View (Визуальный режим ударений) ---------- */

QPlainTextEdit#ttsTextEdit {
    font-size: 14px;
}
QPlainTextEdit[previewMode="true"] {
    background-color: #0f1620;
    border: 1px solid #2b4c73;
}
QPlainTextEdit[previewMode="true"]:focus {
    background-color: #0f1620;
    border: 1px solid #4c8dff;
}

QPushButton#accentToggleBtn {
    background-color: #162436;
    border: 1px solid #355c8a;
    color: #93c5fd;
    font-weight: 700;
}
QPushButton#accentToggleBtn:hover {
    background-color: #1d3048;
    border-color: #4c8dff;
    color: #ffffff;
}
QPushButton#accentToggleBtn:pressed {
    background-color: #122031;
}
QPushButton#accentToggleBtn[editing="true"] {
    background-color: #142c24;
    border: 1px solid #2fbf8f;
    color: #7ee8c4;
}
QPushButton#accentToggleBtn[editing="true"]:hover {
    background-color: #1b3d32;
    border-color: #5fd3ae;
    color: #ffffff;
}
QPushButton#accentToggleBtn:disabled {
    background-color: #12161d;
    border-color: #1d242e;
    color: #525c6a;
}

QLabel#editorModeBadge {
    background-color: #152232;
    border: 1px solid #294566;
    border-radius: 6px;
    padding: 2px 9px;
    color: #7dd3fc;
    font-size: 12px;
    font-weight: 600;
}
QLabel#editorModeBadge[editing="true"] {
    background-color: #211d14;
    border: 1px solid #5c4618;
    color: #fbbf24;
}
"""
