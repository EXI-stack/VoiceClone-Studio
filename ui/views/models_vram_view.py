from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import ACCENT_MODEL_ENGINES, MODELS_DIR, WHISPER_MODEL_SIZES
from core.model_manager import ModelAndVRAMManager
from core.text_processor import RussianAccentizer
from core.tts_engines import LongFormSynthesizer
from database import DatabaseManager
from ui.icons import ICON_ACCENT, ICON_SUCCESS, ICON_WARNING, app_icon
from ui.theme import open_folder_in_explorer
from ui.widgets.modern_combobox import ModernComboBox
from workers.finetune_worker import ModelActionWorker, ModelDownloadWorker

try:
    from ui.dialogs.error_dialog import ErrorReportDialog, format_exception_report
except ImportError:
    ErrorReportDialog = None  # type: ignore

    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = ""):
        return str(exc), str(exc)


class ModelLicenseDialog(QDialog):
    """Диалог уведомления о лицензии весов модели перед началом скачивания."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        parent: Optional[QWidget] = None,
        dialog_title: str = "Лицензия весов модели перед скачиванием",
    ):
        super().__init__(parent)
        self.setWindowTitle(dialog_title)
        self.setMinimumWidth(560)
        self.setMaximumWidth(700)

        self._items = items
        self._has_non_commercial = any(
            bool(ModelAndVRAMManager.get_model_license_info(it["key"]).get("is_non_commercial"))
            for it in items
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Заголовок
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        lbl_icon = QLabel()
        if self._has_non_commercial:
            lbl_icon.setPixmap(app_icon("alert", ICON_WARNING, 26).pixmap(26, 26))
        else:
            lbl_icon.setPixmap(app_icon("check_circle", ICON_SUCCESS, 26).pixmap(26, 26))
        lbl_icon.setFixedSize(30, 30)
        lbl_icon.setAlignment(Qt.AlignCenter)
        header_row.addWidget(lbl_icon)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        if len(items) == 1:
            head_title = f"Условия лицензии: {items[0].get('name', items[0]['key'])}"
            head_sub = (
                f"Ожидаемый объём загрузки: {items[0].get('expected_size', 'н/д')}. "
                "Ознакомьтесь с типом лицензии весов перед скачиванием."
            )
        else:
            head_title = f"Лицензии загружаемых моделей ({len(items)} шт.)"
            head_sub = "Проверьте типы лицензий весов моделей, входящих в загрузку."

        lbl_title = QLabel(head_title)
        lbl_title.setWordWrap(True)
        lbl_title.setStyleSheet("font-size: 15px; font-weight: 800; color: #ffffff;")
        title_col.addWidget(lbl_title)

        lbl_sub = QLabel(head_sub)
        lbl_sub.setWordWrap(True)
        lbl_sub.setStyleSheet("font-size: 12px; color: #8d97a5;")
        title_col.addWidget(lbl_sub)

        header_row.addLayout(title_col, 1)
        root.addLayout(header_row)

        # Карточки лицензий (в ScrollArea, если моделей несколько)
        cards_container = QWidget()
        cards_lay = QVBoxLayout(cards_container)
        cards_lay.setContentsMargins(0, 0, 0, 0)
        cards_lay.setSpacing(10)

        for it in items:
            lic = ModelAndVRAMManager.get_model_license_info(it["key"])
            is_nc = bool(lic.get("is_non_commercial"))

            card = QFrame()
            card.setObjectName("cardFrame")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(12, 10, 12, 10)
            c_lay.setSpacing(6)

            top_line = QHBoxLayout()
            top_line.setSpacing(8)

            m_name = it.get("name") or lic["model_title"]
            lbl_m = QLabel(m_name)
            lbl_m.setWordWrap(True)
            lbl_m.setStyleSheet("font-size: 13px; font-weight: 700; color: #e8ecf2;")
            top_line.addWidget(lbl_m, 1)

            badge = QLabel(lic["license_type"])
            if is_nc:
                badge.setStyleSheet(
                    "background-color: #2b1d10; border: 1px solid #b97408; "
                    "border-radius: 6px; padding: 3px 9px; color: #fbbf24; "
                    "font-size: 11px; font-weight: 700;"
                )
            else:
                badge.setStyleSheet(
                    "background-color: #112922; border: 1px solid #24785b; "
                    "border-radius: 6px; padding: 3px 9px; color: #5fd3ae; "
                    "font-size: 11px; font-weight: 700;"
                )
            top_line.addWidget(badge)
            c_lay.addLayout(top_line)

            lbl_status = QLabel(f"Статус использования: <b>{lic['commercial_status']}</b>")
            lbl_status.setWordWrap(True)
            lbl_status.setStyleSheet(
                f"font-size: 12px; color: {'#f5b553' if is_nc else '#7ee8c4'};"
            )
            c_lay.addWidget(lbl_status)

            lbl_src = QLabel(f"Источник весов: {lic['source']}")
            lbl_src.setWordWrap(True)
            lbl_src.setStyleSheet("font-size: 11px; color: #8d97a5;")
            c_lay.addWidget(lbl_src)

            lbl_desc = QLabel(lic["summary"])
            lbl_desc.setWordWrap(True)
            lbl_desc.setStyleSheet("font-size: 12px; color: #cbd5e1;")
            c_lay.addWidget(lbl_desc)

            if is_nc and lic.get("warning"):
                warn_box = QLabel(f"<b>Предупреждение о некоммерческом использовании:</b><br>{lic['warning']}")
                warn_box.setWordWrap(True)
                warn_box.setStyleSheet(
                    "background-color: #261a11; border: 1px solid #b97408; "
                    "border-radius: 7px; padding: 8px 10px; color: #fde68a; font-size: 12px;"
                )
                c_lay.addWidget(warn_box)

            cards_lay.addWidget(card)

        if len(items) > 1:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(cards_container)
            scroll.setMinimumHeight(260)
            scroll.setMaximumHeight(400)
            root.addWidget(scroll, 1)
        else:
            root.addWidget(cards_container)

        # Чекбокс подтверждения для некоммерческих весов
        self.chk_accept: Optional[QCheckBox] = None
        if self._has_non_commercial:
            self.chk_accept = QCheckBox(
                "Я ознакомился(ась) с лицензией весов и понимаю ограничение на некоммерческое использование"
            )
            self.chk_accept.setStyleSheet("font-weight: 600; color: #fde68a; padding: 4px 0px;")
            self.chk_accept.toggled.connect(self._sync_accept_btn)
            root.addWidget(self.chk_accept)

        # Кнопки
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()

        self.btn_cancel = QPushButton("Отмена")
        self.btn_cancel.setMinimumHeight(36)
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        dl_label = "Принять и скачать" if self._has_non_commercial else "Начать скачивание"
        self.btn_download = QPushButton(app_icon("download", "#ffffff"), dl_label)
        self.btn_download.setObjectName("primaryBtn")
        self.btn_download.setMinimumHeight(36)
        self.btn_download.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_download)

        root.addLayout(btn_row)
        self._sync_accept_btn()

    def _sync_accept_btn(self) -> None:
        if self.chk_accept is not None:
            self.btn_download.setEnabled(self.chk_accept.isChecked())
        else:
            self.btn_download.setEnabled(True)

    @classmethod
    def confirm_single(
        cls,
        model_key: str,
        model_name: str = "",
        expected_size: str = "",
        parent: Optional[QWidget] = None,
    ) -> bool:
        item = {
            "key": model_key,
            "name": model_name or ModelAndVRAMManager.get_model_license_info(model_key)["model_title"],
            "expected_size": expected_size or "н/д",
        }
        dlg = cls([item], parent=parent)
        return dlg.exec() == QDialog.Accepted

    @classmethod
    def confirm_batch(
        cls,
        items: List[Dict[str, Any]],
        parent: Optional[QWidget] = None,
        dialog_title: str = "Лицензии базового пакета моделей",
    ) -> bool:
        if not items:
            return True
        dlg = cls(items, parent=parent, dialog_title=dialog_title)
        return dlg.exec() == QDialog.Accepted


class ModelsVRAMView(QWidget):

    sys_task_started = Signal(str, str, object)
    sys_task_updated = Signal(str, int, str)
    sys_task_finished = Signal(str, bool, str, str)

    def __init__(
        self,
        db: DatabaseManager,
        synthesizer: LongFormSynthesizer,
        asr_engine: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.db = db
        self.synthesizer = synthesizer
        self.asr_engine = asr_engine
        self._active_workers: List[QThread] = []
        self._downloading_keys: Set[str] = set()

        saved_acc = self.db.get_setting("accent_model", "accentik")
        RussianAccentizer.set_active_engine_key(saved_acc)

        self._build_ui()
        self.refresh_catalog()

    def _show_error(self, title: str, summary: str, full_log: str = "") -> None:
        if ErrorReportDialog is not None:
            dlg = ErrorReportDialog(title, summary, full_log or summary, self)
            dlg.exec()
        else:
            QMessageBox.critical(self, title, summary)

    @staticmethod
    def _make_cell_btn(
        text: str,
        obj_name: str = "",
        tooltip: str = "",
        min_w: int = 0,
        icon_name: str = "",
        icon_color: str = "#9aa7b8",
    ) -> QPushButton:
        if icon_name:
            btn = QPushButton(app_icon(icon_name, icon_color), text)
        else:
            btn = QPushButton(text)
        if obj_name:
            btn.setObjectName(obj_name)
        if tooltip:
            btn.setToolTip(tooltip)
        btn.setMinimumHeight(30)
        btn.setMaximumHeight(32)
        if min_w > 0:
            btn.setMinimumWidth(min_w)
        btn.setStyleSheet(
            "QPushButton { padding: 4px 10px; font-size: 12px; font-weight: 600; border-radius: 6px; }"
        )
        return btn

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        top_box = QGroupBox("Панель видеопамяти (VRAM) и активных моделей (LM Studio Control)")
        top_layout = QVBoxLayout(top_box)
        top_layout.setContentsMargins(12, 14, 12, 12)
        top_layout.setSpacing(10)

        vram_row = QHBoxLayout()
        vram_row.setSpacing(10)
        self.lbl_gpu_info = QLabel("Видеокарта: определение...")
        self.lbl_gpu_info.setStyleSheet("font-weight: 700; color: #22d3ee; font-size: 13px;")
        vram_row.addWidget(self.lbl_gpu_info)

        self.vram_bar = QProgressBar()
        self.vram_bar.setRange(0, 100)
        self.vram_bar.setValue(0)
        self.vram_bar.setMinimumWidth(240)
        self.vram_bar.setFixedHeight(22)
        vram_row.addWidget(self.vram_bar, 1)

        self.btn_refresh = QPushButton(app_icon("refresh"), "Обновить")
        self.btn_refresh.setMinimumHeight(34)
        self.btn_refresh.clicked.connect(self.refresh_catalog)
        vram_row.addWidget(self.btn_refresh)

        self.btn_free = QPushButton(app_icon("eject", "#ffffff"), "Выгрузить все модели из VRAM")
        self.btn_free.setObjectName("primaryBtn")
        self.btn_free.setMinimumHeight(34)
        self.btn_free.clicked.connect(self._free_vram_clicked)
        vram_row.addWidget(self.btn_free)

        btn_open_dir = QPushButton(app_icon("folder_open"), "Папка data/models")
        btn_open_dir.setMinimumHeight(34)
        btn_open_dir.clicked.connect(lambda: open_folder_in_explorer(MODELS_DIR))
        vram_row.addWidget(btn_open_dir)
        top_layout.addLayout(vram_row)

        selectors_grid = QGridLayout()
        selectors_grid.setHorizontalSpacing(12)
        selectors_grid.setVerticalSpacing(8)

        lbl_w = QLabel("Активный профиль распознавания речи (Faster-Whisper):")
        lbl_w.setStyleSheet("color: #cbd5e1; font-weight: 600;")
        selectors_grid.addWidget(lbl_w, 0, 0)

        self.combo_whisper = ModernComboBox()
        self.combo_whisper.setMinimumHeight(34)
        current_w = self.db.get_setting("whisper_size", "small")
        self.combo_whisper.blockSignals(True)
        sel_w_idx = 0
        for i, (k, desc) in enumerate(WHISPER_MODEL_SIZES.items()):
            self.combo_whisper.addItem(desc, k)
            if k == current_w:
                sel_w_idx = i
        self.combo_whisper.setCurrentIndex(sel_w_idx)
        self.combo_whisper.blockSignals(False)
        self.combo_whisper.currentIndexChanged.connect(self._on_whisper_changed)
        selectors_grid.addWidget(self.combo_whisper, 0, 1)

        lbl_acc = QLabel("Активная нейросеть расстановки ударений (NLP Accent):")
        lbl_acc.setStyleSheet("color: #38bdf8; font-weight: 600;")
        selectors_grid.addWidget(lbl_acc, 1, 0)

        self.combo_accent = ModernComboBox()
        self.combo_accent.setMinimumHeight(34)
        current_acc = self.db.get_setting("accent_model", "accentik")
        self.combo_accent.blockSignals(True)
        sel_acc_idx = 0
        for i, (k, desc) in enumerate(ACCENT_MODEL_ENGINES.items()):
            self.combo_accent.addItem(desc, k)
            if k == current_acc:
                sel_acc_idx = i
        self.combo_accent.setCurrentIndex(sel_acc_idx)
        self.combo_accent.blockSignals(False)
        self.combo_accent.currentIndexChanged.connect(self._on_accent_changed)
        selectors_grid.addWidget(self.combo_accent, 1, 1)

        selectors_grid.setColumnStretch(1, 1)
        top_layout.addLayout(selectors_grid)

        layout.addWidget(top_box)

        cat_box = QGroupBox("Локальные нейросети проекта (Скачивание, Лицензии, Загрузка в VRAM, Удаление)")
        cat_layout = QVBoxLayout(cat_box)
        cat_layout.setContentsMargins(10, 14, 10, 10)
        cat_layout.setSpacing(8)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Модель нейросети", "Тип", "Лицензия", "Объём", "На диске", "Статус", "Управление (LM Studio)"]
        )
        self.table.horizontalHeader().setFixedHeight(36)
        self.table.verticalHeader().setDefaultSectionSize(52)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setMinimumSectionSize(80)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Fixed)
        self.table.setColumnWidth(6, 365)
        self.table.setMinimumHeight(340)
        cat_layout.addWidget(self.table, 1)

        self.lbl_status = QLabel("Готов к управлению моделями.")
        self.lbl_status.setStyleSheet("color: #38bdf8; font-weight: 600;")
        cat_layout.addWidget(self.lbl_status)
        layout.addWidget(cat_box, 3)

        ft_box = QGroupBox("Пользовательские дообученные модели (Fine-Tuned чекпоинты голосов)")
        ft_layout = QVBoxLayout(ft_box)
        ft_layout.setContentsMargins(10, 14, 10, 10)

        self.ft_table = QTableWidget(0, 4)
        self.ft_table.setHorizontalHeaderLabels(
            ["Профиль голоса", "Файл весов", "Размер на диске", "Действия"]
        )
        self.ft_table.horizontalHeader().setFixedHeight(34)
        self.ft_table.verticalHeader().setDefaultSectionSize(48)
        self.ft_table.verticalHeader().setVisible(False)
        self.ft_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.ft_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.ft_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.ft_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.ft_table.setColumnWidth(3, 250)
        self.ft_table.setMinimumHeight(120)
        ft_layout.addWidget(self.ft_table)
        layout.addWidget(ft_box, 1)

    def _on_whisper_changed(self) -> None:
        w_size = self.combo_whisper.currentData() or "small"
        self.db.set_setting("whisper_size", w_size)
        if self.asr_engine is not None:
            self.asr_engine.set_model_size(w_size)
        self.lbl_status.setText(f"Активная модель распознавания переключена на Faster-Whisper [{w_size}].")
        self.refresh_catalog()

    def _select_whisper_from_row(self, w_size: str) -> None:
        self.db.set_setting("whisper_size", w_size)
        if self.asr_engine is not None:
            self.asr_engine.set_model_size(w_size)
        self.combo_whisper.blockSignals(True)
        for i in range(self.combo_whisper.count()):
            if self.combo_whisper.itemData(i) == w_size:
                self.combo_whisper.setCurrentIndex(i)
                break
        self.combo_whisper.blockSignals(False)
        self.lbl_status.setText(f"Модель Faster-Whisper [{w_size}] выбрана как основная.")
        self.refresh_catalog()

    def _on_accent_changed(self) -> None:
        acc_key = self.combo_accent.currentData() or "accentik"
        self.db.set_setting("accent_model", acc_key)
        RussianAccentizer.set_active_engine_key(acc_key)
        title = "Accentik (TeraSpace/accentik)" if acc_key == "accentik" else "RUAccent Turbo 3.1"
        self.lbl_status.setText(f"Активная нейросеть ударений переключена на {title}.")
        self.refresh_catalog()

    def _select_accent_from_row(self, acc_key: str) -> None:
        self.db.set_setting("accent_model", acc_key)
        RussianAccentizer.set_active_engine_key(acc_key)
        self.combo_accent.blockSignals(True)
        for i in range(self.combo_accent.count()):
            if self.combo_accent.itemData(i) == acc_key:
                self.combo_accent.setCurrentIndex(i)
                break
        self.combo_accent.blockSignals(False)
        title = "Accentik (TeraSpace/accentik)" if acc_key == "accentik" else "RUAccent Turbo 3.1"
        self.lbl_status.setText(f"Нейросеть ударений {title} выбрана как основная.")
        self.refresh_catalog()

    def _free_vram_clicked(self) -> None:
        msg = ModelAndVRAMManager.free_all_vram(
            synthesizer=self.synthesizer,
            asr_engine=self.asr_engine,
        )
        self.lbl_status.setText(msg)
        self.refresh_catalog()

    def refresh_catalog(self) -> None:
        vram = ModelAndVRAMManager.get_vram_status()
        self.lbl_gpu_info.setText(vram["formatted"])
        self.vram_bar.setValue(int(vram.get("percent", 0)))

        w_size = self.db.get_setting("whisper_size", "small")
        acc_key = self.db.get_setting("accent_model", "accentik")
        RussianAccentizer.set_active_engine_key(acc_key)

        models = ModelAndVRAMManager.get_models_catalog_status(
            active_whisper_size=w_size,
            active_accent_model=acc_key,
            synthesizer=self.synthesizer,
            asr_engine=self.asr_engine,
        )
        self.table.setRowCount(0)
        self.table.setRowCount(len(models))

        for row, m in enumerate(models):
            n_item = QTableWidgetItem(m["name"])
            n_item.setFlags(n_item.flags() & ~Qt.ItemIsEditable)

            c_item = QTableWidgetItem(f"  {m['category']}  ")
            c_item.setFlags(c_item.flags() & ~Qt.ItemIsEditable)

            lic_badge = m.get("license_badge") or m.get("license_type", "MIT")
            is_nc = bool(m.get("is_non_commercial", False))
            lic_item = QTableWidgetItem(f"  {lic_badge}  ")
            lic_item.setFlags(lic_item.flags() & ~Qt.ItemIsEditable)
            lic_item.setForeground(QColor("#fbbf24" if is_nc else "#5fd3ae"))
            lic_tip = f"{m.get('license_type', lic_badge)}\n{m.get('license_summary', '')}".strip()
            lic_item.setToolTip(lic_tip)

            e_item = QTableWidgetItem(f"  {m['expected_size']}  ")
            e_item.setFlags(e_item.flags() & ~Qt.ItemIsEditable)

            d_item = QTableWidgetItem(f"  {m['disk_size_mb']} МБ  ")
            d_item.setFlags(d_item.flags() & ~Qt.ItemIsEditable)

            if m["in_vram"]:
                st_text, st_color = "● В памяти (VRAM)", "#2fbf8f"
            elif m["is_downloaded"]:
                st_text, st_color = "● Скачана (на диске)", "#4c8dff"
            elif m["key"] in self._downloading_keys:
                st_text, st_color = "◌ Скачивается...", "#fbbf24"
            else:
                st_text, st_color = "○ Не скачана", "#8d97a5"
            if m.get("is_active_whisper") or m.get("is_active_accent"):
                st_text = f"★ Активна | {st_text}"

            s_item = QTableWidgetItem(f"  {st_text}  ")
            s_item.setFlags(s_item.flags() & ~Qt.ItemIsEditable)
            s_item.setForeground(QColor(st_color))

            self.table.setItem(row, 0, n_item)
            self.table.setItem(row, 1, c_item)
            self.table.setItem(row, 2, lic_item)
            self.table.setItem(row, 3, e_item)
            self.table.setItem(row, 4, d_item)
            self.table.setItem(row, 5, s_item)

            cell = QWidget()
            hl = QHBoxLayout(cell)
            hl.setContentsMargins(6, 4, 6, 4)
            hl.setSpacing(6)

            m_key = m["key"]
            w_sub = m.get("whisper_size", "")
            a_sub = m.get("accent_key", "")

            if w_sub and not m.get("is_active_whisper"):
                btn_use = self._make_cell_btn(
                    "Выбрать",
                    tooltip="Сделать эту модель Faster-Whisper активной по умолчанию.",
                    min_w=88,
                    icon_name="star",
                )
                btn_use.clicked.connect(lambda checked=False, ws=w_sub: self._select_whisper_from_row(ws))
                hl.addWidget(btn_use)

            if a_sub and not m.get("is_active_accent"):
                btn_use_acc = self._make_cell_btn(
                    "Выбрать",
                    tooltip="Сделать эту нейросеть расстановки ударений активной по умолчанию.",
                    min_w=88,
                    icon_name="star",
                )
                btn_use_acc.clicked.connect(lambda checked=False, ak=a_sub: self._select_accent_from_row(ak))
                hl.addWidget(btn_use_acc)

            if not m["is_downloaded"]:
                btn_dl = self._make_cell_btn(
                    "Скачивание..." if m_key in self._downloading_keys else "Скачать",
                    obj_name="primaryBtn",
                    tooltip=f"Лицензия: {m.get('license_type', lic_badge)}. Скачать веса в data/models.",
                    min_w=110,
                    icon_name="download",
                    icon_color="#ffffff",
                )
                btn_dl.setEnabled(m_key not in self._downloading_keys)
                btn_dl.clicked.connect(
                    lambda checked=False, k=m_key, ws=w_sub, nm=m["name"], sz=m["expected_size"]: self._download_model(
                        k, ws, model_name=nm, expected_size=sz
                    )
                )
                hl.addWidget(btn_dl)
            else:
                if (
                    m_key in ("f5_tts_ru", "silero_ru", "accentik", "ruaccent")
                    or m_key.startswith("faster_whisper:")
                ):
                    if m["in_vram"]:
                        btn_ej = self._make_cell_btn(
                            "Выгрузить",
                            obj_name="warningBtn",
                            tooltip="Выгрузить модель из оперативной / видеопамяти.",
                            min_w=102,
                            icon_name="eject",
                            icon_color="#ffffff",
                        )
                        btn_ej.clicked.connect(lambda checked=False, k=m_key: self._unload_model(k))
                        hl.addWidget(btn_ej)
                    else:
                        btn_ld = self._make_cell_btn(
                            "В память",
                            tooltip="Предзагрузить модель в память для мгновенного отклика.",
                            min_w=96,
                            icon_name="zap",
                        )
                        btn_ld.clicked.connect(lambda checked=False, k=m_key: self._load_model(k))
                        hl.addWidget(btn_ld)

                btn_dir = self._make_cell_btn(
                    "",
                    tooltip="Открыть папку модели в Проводнике.",
                    min_w=36,
                    icon_name="folder_open",
                )
                p_obj = Path(m["path"])
                target_dir = p_obj if p_obj.is_dir() else p_obj.parent
                btn_dir.clicked.connect(lambda checked=False, td=target_dir: open_folder_in_explorer(td))
                hl.addWidget(btn_dir)

                btn_del = self._make_cell_btn(
                    "Удалить",
                    obj_name="dangerBtn",
                    tooltip="Удалить файлы модели с диска для освобождения места.",
                    min_w=90,
                    icon_name="trash",
                    icon_color="#f1949b",
                )
                btn_del.clicked.connect(
                    lambda checked=False, k=m_key, nm=m["name"]: self._delete_model(k, nm)
                )
                hl.addWidget(btn_del)

            self.table.setCellWidget(row, 6, cell)

        self._refresh_finetuned_table()

    def _refresh_finetuned_table(self) -> None:
        ft_list = ModelAndVRAMManager.get_finetuned_models_list()
        self.ft_table.setRowCount(0)
        self.ft_table.setRowCount(len(ft_list))

        for row, item in enumerate(ft_list):
            p_item = QTableWidgetItem(f"★ {item['profile_name']}")
            p_item.setFlags(p_item.flags() & ~Qt.ItemIsEditable)

            f_item = QTableWidgetItem(item["filename"])
            f_item.setFlags(f_item.flags() & ~Qt.ItemIsEditable)

            s_item = QTableWidgetItem(f"  {item['size_mb']} МБ  ")
            s_item.setFlags(s_item.flags() & ~Qt.ItemIsEditable)

            self.ft_table.setItem(row, 0, p_item)
            self.ft_table.setItem(row, 1, f_item)
            self.ft_table.setItem(row, 2, s_item)

            cell = QWidget()
            hl = QHBoxLayout(cell)
            hl.setContentsMargins(6, 4, 6, 4)
            hl.setSpacing(6)

            btn_open = self._make_cell_btn("Папка", min_w=85, icon_name="folder_open")
            btn_open.clicked.connect(
                lambda checked=False, fd=Path(item["folder"]): open_folder_in_explorer(fd)
            )
            hl.addWidget(btn_open)

            btn_del = self._make_cell_btn("Удалить веса", obj_name="dangerBtn", min_w=125, icon_name="trash", icon_color="#f1949b")
            btn_del.clicked.connect(
                lambda checked=False, pt=Path(item["path"]), pn=item["profile_name"]: self._delete_finetuned_ckpt(
                    pt, pn
                )
            )
            hl.addWidget(btn_del)
            self.ft_table.setCellWidget(row, 3, cell)

    def _download_model(
        self,
        model_key: str,
        whisper_size: str = "",
        model_name: str = "",
        expected_size: str = "",
    ) -> None:
        if model_key in self._downloading_keys:
            self.lbl_status.setText(f"Модель {model_key} уже скачивается в фоне.")
            return

        if not ModelLicenseDialog.confirm_single(
            model_key=model_key,
            model_name=model_name,
            expected_size=expected_size,
            parent=self,
        ):
            self.lbl_status.setText(f"Скачивание модели {model_key} отменено пользователем.")
            return

        w_size = whisper_size or self.db.get_setting("whisper_size", "small")
        task_id = f"dl_{model_key}_{w_size}"
        title = f"Скачивание модели: {model_key}"
        self._downloading_keys.add(model_key)
        self.lbl_status.setText(f"Загрузка и проверка модели {model_key}...")
        self.sys_task_started.emit(task_id, title, None)
        self.refresh_catalog()

        worker = ModelDownloadWorker(model_key=model_key, whisper_size=w_size)
        self._active_workers.append(worker)

        def _cleanup_worker() -> None:
            self._downloading_keys.discard(model_key)
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        def _on_status(msg: str) -> None:
            self.lbl_status.setText(msg)
            self.sys_task_updated.emit(task_id, 50, msg)

        def _on_done(msg: str) -> None:
            _cleanup_worker()
            self.lbl_status.setText(msg)
            self.sys_task_finished.emit(task_id, True, msg, "")
            self.refresh_catalog()

        def _on_fail(err: str) -> None:
            _cleanup_worker()
            full_log = getattr(worker, "last_error_log", "") or err
            self.lbl_status.setText(f"Ошибка: {err}")
            self.sys_task_finished.emit(task_id, False, err, full_log)
            self.refresh_catalog()
            self._show_error(f"Ошибка загрузки модели ({model_key})", err, full_log)

        worker.status_msg.connect(_on_status)
        worker.finished_ok.connect(_on_done)
        worker.failed.connect(_on_fail)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _run_model_action_async(self, action: str, model_key: str, start_msg: str) -> None:
        task_id = f"{action}_{model_key}"
        self.lbl_status.setText(start_msg)
        self.sys_task_started.emit(task_id, start_msg, None)

        worker = ModelActionWorker(
            action=action,
            model_key=model_key,
            synthesizer=self.synthesizer,
            asr_engine=self.asr_engine,
        )
        self._active_workers.append(worker)

        def _on_done(msg: str) -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            self.lbl_status.setText(msg)
            self.sys_task_finished.emit(task_id, True, msg, "")
            self.refresh_catalog()

        def _on_fail(err: str) -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            full_log = getattr(worker, "last_error_log", "") or err
            self.lbl_status.setText(f"Ошибка: {err}")
            self.sys_task_finished.emit(task_id, False, err, full_log)
            self.refresh_catalog()
            self._show_error(f"Ошибка управления моделью ({model_key})", err, full_log)

        worker.finished_ok.connect(_on_done)
        worker.failed.connect(_on_fail)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _load_model(self, model_key: str) -> None:
        self._run_model_action_async(
            action="load",
            model_key=model_key,
            start_msg=f"Загрузка модели {model_key} в память (VRAM)...",
        )

    def _unload_model(self, model_key: str) -> None:
        self._run_model_action_async(
            action="unload",
            model_key=model_key,
            start_msg=f"Выгрузка модели {model_key} из памяти...",
        )

    def _delete_model(self, model_key: str, model_name: str) -> None:
        ans = QMessageBox.question(
            self,
            "Удаление модели с диска",
            f"Вы действительно хотите удалить файлы модели:\n«{model_name}»?\n\n"
            "При необходимости вы сможете скачать её заново в любой момент.",
            QMessageBox.Yes | QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        self._run_model_action_async(
            action="delete",
            model_key=model_key,
            start_msg=f"Удаление файлов модели {model_key} с диска...",
        )

    def _delete_finetuned_ckpt(self, ckpt_path: Path, profile_name: str) -> None:
        ans = QMessageBox.question(
            self,
            "Удаление весов Fine-Tuning",
            f"Удалить дообученные веса профиля «{profile_name}» ({ckpt_path.name})?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        try:
            self.synthesizer.unload_all()
            ckpt_path.unlink(missing_ok=True)
            self.lbl_status.setText(f"Дообученные веса профиля «{profile_name}» удалены.")
            self._refresh_finetuned_table()
        except Exception as exc:
            summary, full_log = format_exception_report("Удаление Fine-Tuned чекпоинта", exc)
            self._show_error("Ошибка удаления чекпоинта", summary, full_log)
