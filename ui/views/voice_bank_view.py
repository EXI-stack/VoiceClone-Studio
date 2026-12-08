import gc
import hashlib
import re
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from PySide6.QtCore import QRect, QSize, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import (
    BASE_DIR,
    DATA_DIR,
    DATASETS_DIR,
    DEFAULT_EMOTION_CATEGORIES,
    FINETUNE_DEFAULT_CONFIG,
    HF_CACHE_DIR,
    MODELS_DIR,
    PROFILES_DIR,
    TEMP_DIR,
    TORCH_CACHE_DIR,
    TTS_CACHE_DIR,
    VOCAL_ISOLATION_LABEL,
    VOCAL_ISOLATION_TOOLTIP,
)
from core.audio_processor import AudioPreprocessor, MicrophoneRecorder
from core.profile_packager import ProfilePackager
from core.trainer import DatasetItem, VoiceTrainerPipeline
from core.tts_engines import LongFormSynthesizer
from database import DatabaseManager
from ui.dialogs.multi_recorder_dlg import MultiClipRecorderDialog
from ui.icons import app_icon, render_pixmap
from ui.theme import AUDIO_EXTENSIONS, safe_copy_file
from ui.widgets.collapsible_box import CollapsibleBox
from ui.widgets.modern_combobox import ModernComboBox
from ui.widgets.transport_bar import SafeAudioPlayerController
from workers.dataset_worker import DatasetPrepWorker
from workers.finetune_worker import FineTuneWorker
from workers.job_queue_worker import TranscribeRefWorker

try:
    from ui.dialogs.error_dialog import ErrorReportDialog, format_exception_report
except ImportError:
    ErrorReportDialog = None  # type: ignore

    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


_GENERIC_TEMP_TOKENS = {
    "ref",
    "wav",
    "tmp",
    "temp",
    "clips",
    "full",
    "comp",
    "slot",
    "mod",
    "synth",
    "cache",
    "audio",
    "voice",
    "test",
    "prompt",
    "playback",
    "main",
}


class VoiceProfileCardDelegate(QStyledItemDelegate):
    """Отрисовка карточки голоса в списке: название/бейджи + описание тембра."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        painter.save()
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""

        widget = opt.widget
        style = widget.style() if widget else None
        if style is not None:
            style.drawPrimitive(QStyle.PE_PanelItemViewItem, opt, painter, widget)

        profile = index.data(Qt.UserRole) or {}
        title = str(index.data(Qt.UserRole + 1) or index.data(Qt.DisplayRole) or "")
        desc = str(profile.get("description") or "").strip()

        is_selected = bool(opt.state & QStyle.State_Selected)

        # Векторная иконка голоса слева от карточки
        icon_color = "#ffffff" if is_selected else "#4c8dff"
        icon_pm = render_pixmap("mic", icon_color, 15)
        icon_y = opt.rect.top() + 12
        painter.drawPixmap(opt.rect.left() + 12, icon_y, icon_pm)

        rect = opt.rect.adjusted(38, 7, -12, -10)

        title_font = QFont(opt.font)
        title_font.setBold(is_selected or bool(desc))
        painter.setFont(title_font)
        painter.setPen(QColor("#ffffff") if is_selected else QColor("#f4f4f8"))

        title_fm = QFontMetrics(title_font)
        title_h = title_fm.height()

        if desc:
            title_rect = QRect(rect.left(), rect.top(), rect.width(), title_h)
            elided_title = title_fm.elidedText(title, Qt.ElideRight, title_rect.width())
            painter.drawText(title_rect, Qt.AlignLeft | Qt.AlignVCenter, elided_title)

            desc_font = QFont(opt.font)
            if desc_font.pixelSize() > 0:
                desc_font.setPixelSize(max(10, desc_font.pixelSize() - 1))
            elif desc_font.pointSizeF() > 0:
                desc_font.setPointSizeF(max(8.5, desc_font.pointSizeF() - 1.0))
            desc_font.setBold(False)
            painter.setFont(desc_font)
            painter.setPen(QColor("#cbd5e1") if is_selected else QColor("#94a3b8"))

            desc_fm = QFontMetrics(desc_font)
            desc_rect = QRect(rect.left(), title_rect.bottom() + 3, rect.width(), desc_fm.height())
            elided_desc = desc_fm.elidedText(desc, Qt.ElideRight, desc_rect.width())
            painter.drawText(desc_rect, Qt.AlignLeft | Qt.AlignVCenter, elided_desc)
        else:
            elided_title = title_fm.elidedText(title, Qt.ElideRight, rect.width())
            painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, elided_title)

        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        profile = index.data(Qt.UserRole) or {}
        desc = str(profile.get("description") or "").strip()
        return QSize(option.rect.width(), 58 if desc else 42)


class VoiceBankView(QWidget):
    profiles_updated = Signal()
    use_profile_requested = Signal(int)
    sys_task_started = Signal(str, str, object)
    sys_task_updated = Signal(str, int, str)
    sys_task_finished = Signal(str, bool, str, str)

    def __init__(
        self,
        db: DatabaseManager,
        recorder: MicrophoneRecorder,
        trainer: VoiceTrainerPipeline,
        synthesizer: LongFormSynthesizer,
        audio_ctrl: SafeAudioPlayerController,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.db = db
        self.recorder = recorder
        self.trainer = trainer
        self.synthesizer = synthesizer
        self.audio_ctrl = audio_ctrl
        self._active_workers: List[QThread] = []
        self._last_ref_worker: Optional[TranscribeRefWorker] = None
        self._last_ds_worker: Optional[DatasetPrepWorker] = None
        self._last_ft_worker: Optional[FineTuneWorker] = None
        self._unsaved_temp_artifacts: Set[Path] = set()
        self._profile_temp_artifacts: Dict[int, Set[Path]] = {}

        self.current_profile_id: Optional[int] = None
        self.current_source_files: List[Path] = []
        self.current_cleaned_clips: List[Path] = []
        self.current_raw_recording: Optional[Path] = None
        self.current_ref_audio: Optional[Path] = None
        self.current_ref_dur: float = 0.0
        self.current_dataset_dir: Optional[Path] = None
        self.last_recorded_folder: Optional[Path] = None

        self._build_ui()
        self.refresh_profiles_list(select_name=None, populate_editor=False)
        self.reset_editor_to_new()

    def _show_error(self, title: str, summary: str, full_log: str = "") -> None:
        if ErrorReportDialog is not None:
            dlg = ErrorReportDialog(title, summary, full_log or summary, self)
            dlg.exec()
        else:
            QMessageBox.critical(self, title, summary)

    def on_external_file_trimmed(self, cropped_path_str: str, new_dur: float) -> None:
        cropped_p = Path(cropped_path_str)
        if self.current_ref_audio and self.current_ref_audio.exists():
            try:
                if self.current_ref_audio.resolve() == cropped_p.resolve():
                    self.current_ref_dur = float(new_dur)
                    self.lbl_ref_status.setText(
                        f"Образец голоса обрезан ({new_dur:.1f} сек). Нажмите «Сохранить», чтобы закрепить изменения."
                    )
                    self._update_reference_quality_indicator(cropped_p)
            except Exception:
                pass

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        splitter = QSplitter(Qt.Horizontal)

        left_box = QGroupBox("Мои сохранённые голоса")
        left_layout = QVBoxLayout(left_box)
        left_layout.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Найти голос по имени или тембру...")
        self.search_input.textChanged.connect(self._filter_profiles_list)
        left_layout.addWidget(self.search_input)

        self.btn_new_profile = QPushButton(app_icon("plus", "#ffffff"), "Создать новый голос с нуля")
        self.btn_new_profile.setObjectName("primaryBtn")
        self.btn_new_profile.setMinimumHeight(36)
        self.btn_new_profile.clicked.connect(self.reset_editor_to_new)
        left_layout.addWidget(self.btn_new_profile)

        self.profiles_list = QListWidget()
        self.profiles_list.setItemDelegate(VoiceProfileCardDelegate(self.profiles_list))
        self.profiles_list.setUniformItemSizes(False)
        self.profiles_list.itemClicked.connect(self._on_profile_clicked)
        self.profiles_list.itemDoubleClicked.connect(self._on_profile_double_clicked)
        left_layout.addWidget(self.profiles_list, 1)

        self.btn_use_selected = QPushButton(app_icon("rocket", "#ffffff"), "Озвучить текст этим голосом")
        self.btn_use_selected.setObjectName("successBtn")
        self.btn_use_selected.setMinimumHeight(40)
        self.btn_use_selected.clicked.connect(self._use_selected_profile_in_studio)
        left_layout.addWidget(self.btn_use_selected)

        row_actions1 = QHBoxLayout()
        self.btn_play_selected = QPushButton(app_icon("play"), "Слушать")
        self.btn_play_selected.clicked.connect(self._play_selected_profile_ref)

        self.btn_delete_profile = QPushButton(app_icon("trash", "#f1949b"), "Удалить")
        self.btn_delete_profile.setObjectName("dangerBtn")
        self.btn_delete_profile.clicked.connect(self._delete_selected_profile)
        row_actions1.addWidget(self.btn_play_selected)
        row_actions1.addWidget(self.btn_delete_profile)
        left_layout.addLayout(row_actions1)

        row_vprofile = QHBoxLayout()
        self.btn_import_vprofile = QPushButton(app_icon("download"), "Импорт .vprofile")
        self.btn_import_vprofile.clicked.connect(self._import_vprofile_archive)

        self.btn_export_vprofile = QPushButton(app_icon("box"), "Экспорт .vprofile")
        self.btn_export_vprofile.clicked.connect(self._export_selected_vprofile)
        row_vprofile.addWidget(self.btn_import_vprofile)
        row_vprofile.addWidget(self.btn_export_vprofile)
        left_layout.addLayout(row_vprofile)

        right_box = QGroupBox("Мастер клонирования и настройки голоса")
        right_layout = QVBoxLayout(right_box)
        right_layout.setSpacing(10)

        step1_card = QFrame()
        step1_card.setObjectName("highlightCard")
        s1_layout = QVBoxLayout(step1_card)
        s1_layout.setContentsMargins(12, 10, 12, 10)
        s1_layout.setSpacing(8)

        s1_row1 = QHBoxLayout()
        s1_row1.setSpacing(10)
        self.lbl_editor_mode = QLabel("Новый голос")
        self.lbl_editor_mode.setStyleSheet("font-size: 14px; font-weight: bold; color: #34d399; border: none;")
        s1_row1.addWidget(self.lbl_editor_mode)
        s1_row1.addSpacing(8)

        lbl_name = QLabel("Шаг 1. Как назовём голос:")
        lbl_name.setStyleSheet("font-weight: 700; color: #e2e8f0; border: none;")
        s1_row1.addWidget(lbl_name)

        self.input_profile_name = QLineEdit()
        self.input_profile_name.setPlaceholderText("Например: Мой голос (Иван) или Геральт...")
        self.input_profile_name.setMinimumHeight(34)
        s1_row1.addWidget(self.input_profile_name, 1)
        s1_layout.addLayout(s1_row1)

        s1_row2 = QHBoxLayout()
        s1_row2.setSpacing(10)
        lbl_desc = QLabel("Описание / Тембр:")
        lbl_desc.setStyleSheet("font-weight: 600; color: #cbd5e1; border: none;")
        s1_row2.addWidget(lbl_desc)

        self.input_profile_description = QLineEdit()
        self.input_profile_description.setPlaceholderText(
            "Например: Мужской, хриплый — стражник / Женский, тёплый — диктор..."
        )
        self.input_profile_description.setMinimumHeight(32)
        s1_row2.addWidget(self.input_profile_description, 1)
        s1_layout.addLayout(s1_row2)

        right_layout.addWidget(step1_card)

        step2_card = QFrame()
        step2_card.setObjectName("cardFrame")
        s2_layout = QVBoxLayout(step2_card)
        s2_layout.setContentsMargins(12, 12, 12, 12)
        s2_layout.setSpacing(8)

        lbl_s2 = QLabel(
            "Шаг 2. Образец для быстрого клонирования (или загрузите длинный файл сразу в Про-настройки → Fine-Tuning):"
        )
        lbl_s2.setStyleSheet("font-weight: 700; color: #93c5fd; border: none;")
        s2_layout.addWidget(lbl_s2)

        rec_row = QHBoxLayout()
        rec_row.setSpacing(10)
        self.btn_open_recorder = QPushButton(app_icon("mic", "#ffffff"), "Записать свой голос с микрофона")
        self.btn_open_recorder.setObjectName("primaryBtn")
        self.btn_open_recorder.setMinimumHeight(42)
        self.btn_open_recorder.clicked.connect(self._open_multi_recorder_dialog)

        self.btn_import_wav = QPushButton(app_icon("folder_open"), "Выбрать готовый аудиофайл (WAV / MP3 / OGG)")
        self.btn_import_wav.setMinimumHeight(42)
        self.btn_import_wav.clicked.connect(lambda: self._import_reference_files(append=False))

        self.btn_add_more_wav = QPushButton(app_icon("plus"), "Ещё файлы")
        self.btn_add_more_wav.setMinimumHeight(42)
        self.btn_add_more_wav.clicked.connect(lambda: self._import_reference_files(append=True))

        rec_row.addWidget(self.btn_open_recorder, 2)
        rec_row.addWidget(self.btn_import_wav, 2)
        rec_row.addWidget(self.btn_add_more_wav, 1)
        s2_layout.addLayout(rec_row)

        self.lbl_ref_status = QLabel(
            "Нажмите одну из кнопок выше для быстрого клонирования, либо откройте «Про-настройки» ниже для нарезки книги/датасета."
        )
        self.lbl_ref_status.setStyleSheet("color: #38bdf8; font-weight: 600; border: none;")
        self.lbl_ref_status.setWordWrap(True)
        s2_layout.addWidget(self.lbl_ref_status)

        self.ref_quality_frame = QFrame()
        self.ref_quality_frame.setVisible(False)
        q_layout = QHBoxLayout(self.ref_quality_frame)
        q_layout.setContentsMargins(10, 7, 10, 7)
        q_layout.setSpacing(10)

        self.lbl_ref_quality_badge = QLabel("")
        self.lbl_ref_quality_badge.setStyleSheet("font-weight: 700; font-size: 13px; border: none;")
        q_layout.addWidget(self.lbl_ref_quality_badge)

        self.lbl_ref_quality_details = QLabel("")
        self.lbl_ref_quality_details.setWordWrap(True)
        self.lbl_ref_quality_details.setStyleSheet("font-size: 12px; color: #e2e8f0; border: none;")
        q_layout.addWidget(self.lbl_ref_quality_details, 1)
        s2_layout.addWidget(self.ref_quality_frame)

        preview_row = QHBoxLayout()
        lbl_ref_txt = QLabel("Распознанный текст эталона (можно поправить):")
        lbl_ref_txt.setStyleSheet("color: #94a3b8; font-size: 12px; border: none;")
        preview_row.addWidget(lbl_ref_txt)
        preview_row.addStretch()

        self.btn_quick_to_ft = QPushButton(app_icon("cpu"), "Нарезать весь файл в Датасет (Fine-Tuning)")
        self.btn_quick_to_ft.setEnabled(False)
        self.btn_quick_to_ft.setToolTip(
            "Разбить весь загруженный длинный файл на сэмплы по 4–9 сек для глубокого обучения."
        )
        self.btn_quick_to_ft.clicked.connect(self._send_current_files_to_finetune)
        preview_row.addWidget(self.btn_quick_to_ft)

        self.btn_play_current_ref = QPushButton(app_icon("play"), "Прослушать образец")
        self.btn_play_current_ref.setEnabled(False)
        self.btn_play_current_ref.clicked.connect(self._play_current_ref_prompt)
        preview_row.addWidget(self.btn_play_current_ref)

        self.btn_play_full_comp = QPushButton(app_icon("play"), "Вся склейка")
        self.btn_play_full_comp.setEnabled(False)
        self.btn_play_full_comp.clicked.connect(self._play_current_full_comp)
        preview_row.addWidget(self.btn_play_full_comp)
        s2_layout.addLayout(preview_row)

        self.input_ref_text = QPlainTextEdit()
        self.input_ref_text.setPlaceholderText(
            "Здесь автоматически появится текст после записи с микрофона или выбора аудиофайла..."
        )
        self.input_ref_text.setMaximumHeight(68)
        s2_layout.addWidget(self.input_ref_text)
        right_layout.addWidget(step2_card)

        step3_card = QFrame()
        step3_card.setObjectName("highlightCard")
        s3_layout = QHBoxLayout(step3_card)
        s3_layout.setContentsMargins(12, 10, 12, 10)
        s3_layout.setSpacing(10)

        self.btn_save_and_speak = QPushButton(app_icon("rocket", "#ffffff"), "Сохранить голос и сразу озвучить текст")
        self.btn_save_and_speak.setObjectName("successBtn")
        self.btn_save_and_speak.setMinimumHeight(44)
        self.btn_save_and_speak.clicked.connect(self._save_and_go_to_studio)

        self.btn_save_profile = QPushButton(app_icon("save"), "Просто сохранить в библиотеку")
        self.btn_save_profile.setMinimumHeight(44)
        self.btn_save_profile.clicked.connect(lambda: self.save_profile_and_bucket(silent=False))

        s3_layout.addWidget(self.btn_save_and_speak, 2)
        s3_layout.addWidget(self.btn_save_profile, 1)
        right_layout.addWidget(step3_card)

        self.pro_box = CollapsibleBox(
            "Про-настройки: Эмоции персонажа, Очистка от шума игры и Глубокое обучение (Fine-Tuning)",
            expanded=False,
        )
        self.inner_tabs = QTabWidget()
        self.inner_tabs.addTab(
            self._build_pro_emotions_subtab(),
            app_icon("masks"),
            "Категории эмоций и ИИ-очистка звука",
        )
        self.inner_tabs.addTab(
            self._build_finetune_subtab(),
            app_icon("cpu"),
            "Датасет и Глубокое обучение (Fine-Tuning)",
        )
        self.pro_box.content_layout.addWidget(self.inner_tabs)
        right_layout.addWidget(self.pro_box, 1)
        right_layout.addStretch()

        splitter.addWidget(left_box)
        splitter.addWidget(right_box)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter)

    def _build_pro_emotions_subtab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        opts_col = QVBoxLayout()
        opts_col.setSpacing(4)
        self.chk_vocal_isolation = QCheckBox(VOCAL_ISOLATION_LABEL)
        self.chk_vocal_isolation.setChecked(False)
        self.chk_vocal_isolation.setToolTip(VOCAL_ISOLATION_TOOLTIP)
        opts_col.addWidget(self.chk_vocal_isolation)

        self.chk_keep_full_ref = QCheckBox("Оставлять длинный эталон до 45 сек (для XTTS-v2 и длинных референсов)")
        self.chk_keep_full_ref.setChecked(False)
        opts_col.addWidget(self.chk_keep_full_ref)
        layout.addLayout(opts_col)

        cat_row = QHBoxLayout()
        cat_row.addWidget(QLabel("Записываемая категория эмоции:"))
        self.combo_emotion_cat = ModernComboBox()
        for c in DEFAULT_EMOTION_CATEGORIES:
            self.combo_emotion_cat.addItem(c)
        cat_row.addWidget(self.combo_emotion_cat, 1)

        self.btn_add_custom_cat = QPushButton(app_icon("plus"), "Своя эмоция")
        self.btn_add_custom_cat.clicked.connect(self._add_custom_emotion_category)
        cat_row.addWidget(self.btn_add_custom_cat)

        self.chk_make_default_emo = QCheckBox("Основная по умолчанию")
        self.chk_make_default_emo.setChecked(True)
        cat_row.addWidget(self.chk_make_default_emo)
        layout.addLayout(cat_row)

        self.emotions_table = QTableWidget(0, 4)
        self.emotions_table.setHorizontalHeaderLabels(
            ["Категория эмоции", "Длит.", "Расшифровка эталона", "Действие"]
        )
        self.emotions_table.horizontalHeader().setFixedHeight(34)
        self.emotions_table.verticalHeader().setDefaultSectionSize(38)
        self.emotions_table.verticalHeader().setVisible(False)
        self.emotions_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.emotions_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.emotions_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.emotions_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.emotions_table.setMinimumHeight(150)
        self.emotions_table.setMaximumHeight(220)
        self.emotions_table.itemClicked.connect(self._on_emotion_row_clicked)
        layout.addWidget(self.emotions_table)

        ft_jump_row = QHBoxLayout()
        self.btn_send_to_finetune = QPushButton(
            app_icon("rocket"),
            "Сохранить сэмплы и передать во вкладку «Глубокое обучение (Fine-Tuning)»",
        )
        self.btn_send_to_finetune.clicked.connect(self._send_current_files_to_finetune)
        ft_jump_row.addWidget(self.btn_send_to_finetune)
        layout.addLayout(ft_jump_row)

        return page

    def _build_finetune_subtab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        prep_box = QGroupBox("Шаг 1. Сборка и нарезка обучающего датасета (можно загружать напрямую без Шага 2)")
        prep_layout = QVBoxLayout(prep_box)

        chk_row = QHBoxLayout()
        self.chk_ds_accents = QCheckBox("Расставлять ударения (+)")
        self.chk_ds_accents.setChecked(True)
        chk_row.addWidget(self.chk_ds_accents)

        self.chk_ds_group_short = QCheckBox("Объединять короткие фразы (< 3.5 сек) в клипы по 4.5–9 сек")
        self.chk_ds_group_short.setChecked(True)
        chk_row.addWidget(self.chk_ds_group_short)
        chk_row.addStretch()
        prep_layout.addLayout(chk_row)

        self.chk_ds_isolation = QCheckBox(VOCAL_ISOLATION_LABEL)
        self.chk_ds_isolation.setChecked(False)
        self.chk_ds_isolation.setToolTip(VOCAL_ISOLATION_TOOLTIP)
        prep_layout.addWidget(self.chk_ds_isolation)

        btn_row = QHBoxLayout()
        self.btn_ds_select_files = QPushButton(app_icon("folder_open", "#ffffff"), "Выбрать файлы (Создать датасет)")
        self.btn_ds_select_files.setObjectName("primaryBtn")
        self.btn_ds_select_files.clicked.connect(lambda: self._prepare_dataset_dialog(append=False))

        self.btn_ds_append_files = QPushButton(app_icon("plus"), "Добавить файлы")
        self.btn_ds_append_files.clicked.connect(lambda: self._prepare_dataset_dialog(append=True))

        self.btn_ds_select_folder = QPushButton(app_icon("folder"), "Вся папка")
        self.btn_ds_select_folder.clicked.connect(self._prepare_dataset_from_folder)

        self.btn_ds_stop = QPushButton(app_icon("stop", "#f1949b"), "Стоп")
        self.btn_ds_stop.setObjectName("dangerBtn")
        self.btn_ds_stop.setEnabled(False)
        self.btn_ds_stop.clicked.connect(lambda: self.trainer.request_stop())

        btn_row.addWidget(self.btn_ds_select_files)
        btn_row.addWidget(self.btn_ds_append_files)
        btn_row.addWidget(self.btn_ds_select_folder)
        btn_row.addWidget(self.btn_ds_stop)
        prep_layout.addLayout(btn_row)
        layout.addWidget(prep_box)

        table_box = QGroupBox("Шаг 2. Проверка нарезанных сэмплов")
        table_layout = QVBoxLayout(table_box)
        self.dataset_table = QTableWidget(0, 3)
        self.dataset_table.setHorizontalHeaderLabels(["Файл сэмпла", "Длит. (сек)", "Транскрипция (с ударениями +)"])
        self.dataset_table.horizontalHeader().setFixedHeight(34)
        self.dataset_table.verticalHeader().setDefaultSectionSize(34)
        self.dataset_table.verticalHeader().setVisible(False)
        self.dataset_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.dataset_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.dataset_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.dataset_table.setMinimumHeight(150)
        self.dataset_table.setMaximumHeight(220)
        table_layout.addWidget(self.dataset_table)

        t_btns = QHBoxLayout()
        self.btn_play_sample = QPushButton(app_icon("play"), "Прослушать")
        self.btn_play_sample.clicked.connect(self._play_selected_dataset_sample)

        self.btn_use_sample_as_ref = QPushButton(app_icon("star"), "Сделать эталоном профиля")
        self.btn_use_sample_as_ref.setToolTip("Установить выбранный в таблице сэмпл как основной эталон голоса.")
        self.btn_use_sample_as_ref.clicked.connect(self._set_selected_dataset_sample_as_ref)

        self.btn_del_sample = QPushButton(app_icon("trash", "#f1949b"), "Удалить")
        self.btn_del_sample.setObjectName("dangerBtn")
        self.btn_del_sample.clicked.connect(self._delete_selected_dataset_sample)

        self.btn_save_meta = QPushButton(app_icon("save"), "Сохранить правки")
        self.btn_save_meta.clicked.connect(self._save_dataset_table_edits)

        self.lbl_dataset_summary = QLabel("Сэмплов: 0 | Длительность: 0.0 сек")
        self.lbl_dataset_summary.setStyleSheet("color: #38bdf8; font-weight: 600;")

        t_btns.addWidget(self.btn_play_sample)
        t_btns.addWidget(self.btn_use_sample_as_ref)
        t_btns.addWidget(self.btn_del_sample)
        t_btns.addWidget(self.btn_save_meta)
        t_btns.addStretch()
        t_btns.addWidget(self.lbl_dataset_summary)
        table_layout.addLayout(t_btns)
        layout.addWidget(table_box)

        ft_box = QGroupBox("Шаг 3. Запуск обучения F5-TTS Russian (Защита ударений + EMA)")
        ft_layout = QVBoxLayout(ft_box)

        p_row = QHBoxLayout()
        p_row.addWidget(QLabel("Эпохи:"))
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(1, 100)
        self.spin_epochs.setValue(FINETUNE_DEFAULT_CONFIG["epochs"])
        p_row.addWidget(self.spin_epochs)

        p_row.addWidget(QLabel("Learning Rate:"))
        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setDecimals(6)
        self.spin_lr.setRange(0.000002, 0.000100)
        self.spin_lr.setSingleStep(0.000005)
        self.spin_lr.setValue(FINETUNE_DEFAULT_CONFIG["learning_rate"])
        p_row.addWidget(self.spin_lr)

        self.btn_start_ft = QPushButton(app_icon("rocket", "#ffffff"), "Запустить обучение")
        self.btn_start_ft.setObjectName("primaryBtn")
        self.btn_start_ft.clicked.connect(self._start_finetuning)
        p_row.addWidget(self.btn_start_ft)

        self.btn_stop_ft = QPushButton(app_icon("stop", "#f1949b"), "Остановить и сохранить")
        self.btn_stop_ft.setObjectName("dangerBtn")
        self.btn_stop_ft.setEnabled(False)
        self.btn_stop_ft.clicked.connect(lambda: self.trainer.request_stop())
        p_row.addWidget(self.btn_stop_ft)
        ft_layout.addLayout(p_row)

        self.ft_progress = QProgressBar()
        ft_layout.addWidget(self.ft_progress)

        self.ft_log = QPlainTextEdit()
        self.ft_log.setReadOnly(True)
        self.ft_log.setMaximumHeight(80)
        ft_layout.addWidget(self.ft_log)
        layout.addWidget(ft_box)

        return page

    def _save_and_go_to_studio(self) -> None:
        if (not self.current_ref_audio or not self.current_ref_audio.exists()) and self.current_dataset_dir:
            self._auto_fill_ref_from_dataset(self.current_dataset_dir)
        if self.current_ref_audio and self.current_ref_audio.exists():
            prof = self.save_profile_and_bucket(silent=True)
            if prof:
                self.use_profile_requested.emit(int(prof["id"]))
                return
        if self.current_profile_id:
            self.use_profile_requested.emit(int(self.current_profile_id))
        else:
            QMessageBox.warning(
                self,
                "Нет образца голоса",
                "Сначала выберите аудиофайл в Шаге 2 или создайте датасет во вкладке Fine-Tuning.",
            )

    def _use_selected_profile_in_studio(self) -> None:
        item = self.profiles_list.currentItem()
        if item:
            p = item.data(Qt.UserRole)
            if p and "id" in p:
                self.use_profile_requested.emit(int(p["id"]))
                return
        if self.current_profile_id:
            self.use_profile_requested.emit(int(self.current_profile_id))
        else:
            QMessageBox.information(self, "Выберите голос", "Выберите голос слева или создайте новый справа.")

    def _on_profile_double_clicked(self, item: QListWidgetItem) -> None:
        if item:
            p = item.data(Qt.UserRole)
            if p and "id" in p:
                self.use_profile_requested.emit(int(p["id"]))

    def _update_reference_quality_indicator(
        self,
        wav_path: Optional[Path],
        precomputed_report: Optional[Dict[str, Any]] = None,
    ) -> None:
        report = precomputed_report
        if report is None:
            if not wav_path or not wav_path.exists():
                self.ref_quality_frame.setVisible(False)
                self.lbl_ref_quality_badge.clear()
                self.lbl_ref_quality_details.clear()
                return
            try:
                wav, sr = AudioPreprocessor.load_audio(wav_path)
                report = AudioPreprocessor.analyze_reference_quality(wav, sr)
            except Exception:
                self.ref_quality_frame.setVisible(False)
                return

        status = report.get("status", "medium")
        if status == "good":
            bg, border, badge_color = "#132a24", "#10b981", "#34d399"
        elif status == "medium":
            bg, border, badge_color = "#2d2414", "#f59e0b", "#fbbf24"
        else:
            bg, border, badge_color = "#331922", "#f43f5e", "#fda4af"

        self.ref_quality_frame.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 8px; }}"
        )
        self.lbl_ref_quality_badge.setText(str(report.get("status_label", "")))
        self.lbl_ref_quality_badge.setStyleSheet(
            f"font-weight: 700; font-size: 13px; color: {badge_color}; border: none;"
        )

        summary = str(report.get("summary", ""))
        issues = report.get("issues") or []
        details = f"{summary}  —  {', '.join(issues)}" if issues else summary
        self.lbl_ref_quality_details.setText(details)
        self.ref_quality_frame.setToolTip(str(report.get("recommendation", "")))
        self.ref_quality_frame.setVisible(True)

    def _filter_profiles_list(self, query: str) -> None:
        q = query.strip().lower()
        for i in range(self.profiles_list.count()):
            item = self.profiles_list.item(i)
            p = item.data(Qt.UserRole) or {}
            haystack = f"{item.text()} {p.get('description', '')}".lower()
            item.setHidden(bool(q and q not in haystack))

    def reset_editor_to_new(self) -> None:
        self.audio_ctrl.stop()
        self.profiles_list.blockSignals(True)
        self.profiles_list.clearSelection()
        self.profiles_list.setCurrentRow(-1)
        self.profiles_list.blockSignals(False)

        self.current_profile_id = None
        self.current_source_files.clear()
        self.current_cleaned_clips.clear()
        self.current_raw_recording = None
        self.current_ref_audio = None
        self.current_ref_dur = 0.0
        self.current_dataset_dir = None

        self.input_profile_name.clear()
        self.input_profile_description.clear()
        self.input_ref_text.clear()
        self._update_reference_quality_indicator(None)
        self.emotions_table.setRowCount(0)
        self.dataset_table.setRowCount(0)
        self.lbl_dataset_summary.setText("Сэмплов: 0 | Длительность: 0.0 сек")

        self.btn_play_current_ref.setEnabled(False)
        self.btn_play_full_comp.setEnabled(False)
        self.btn_quick_to_ft.setEnabled(False)
        self.lbl_editor_mode.setText("Новый голос")
        self.lbl_editor_mode.setStyleSheet("font-size: 14px; font-weight: bold; color: #2fbf8f; border: none;")
        self.lbl_ref_status.setText(
            "Нажмите «Записать с микрофона» или «Выбрать готовый аудиофайл», либо загрузите файлы сразу в Про-настройках (Fine-Tuning)."
        )

    def refresh_profiles_list(self, select_name: Optional[str] = None, populate_editor: bool = False) -> None:
        profiles = self.db.get_profiles()
        self.profiles_list.blockSignals(True)
        self.profiles_list.clear()

        selected_idx = 0
        found_named = False
        for idx, p in enumerate(profiles):
            buckets = p.get("emotion_buckets", [])
            emo_badge = f" • {len(buckets)} эм." if len(buckets) > 1 else ""
            mode_badge = " ★ Fine-Tuned" if p.get("finetuned_ckpt_path") else ""
            title_label = f"{p['name']}{emo_badge}{mode_badge}"
            desc = str(p.get("description") or "").strip()

            item = QListWidgetItem(f"{title_label} {desc}".strip())
            item.setData(Qt.UserRole, p)
            item.setData(Qt.UserRole + 1, title_label)
            if desc:
                item.setToolTip(f"{p['name']}\nОписание / тембр: {desc}")
            else:
                item.setToolTip(p["name"])
            self.profiles_list.addItem(item)
            if select_name and p["name"] == select_name:
                selected_idx = idx
                found_named = True

        self.profiles_list.blockSignals(False)
        if profiles and populate_editor and (found_named or select_name is not None):
            self.profiles_list.setCurrentRow(selected_idx)
            it = self.profiles_list.item(selected_idx)
            if it:
                self._load_profile_into_editor(it.data(Qt.UserRole))

    def _on_profile_clicked(self, item: QListWidgetItem) -> None:
        if not item:
            return
        self.audio_ctrl.stop()
        p = self.db.get_profile_by_id(int(item.data(Qt.UserRole)["id"]))
        if p:
            self._load_profile_into_editor(p)

    def _load_profile_into_editor(self, p: Dict) -> None:
        self.current_profile_id = int(p["id"])
        self.lbl_editor_mode.setText(f"Выбран: «{p['name']}»")
        self.lbl_editor_mode.setStyleSheet("font-size: 14px; font-weight: bold; color: #93c5fd; border: none;")

        self.input_profile_name.setText(p["name"])
        self.input_profile_description.setText(str(p.get("description") or ""))
        self.input_ref_text.setPlainText(p["ref_text"])
        ref_path = Path(p["ref_audio_path"])
        self.current_ref_audio = ref_path

        profile_dir = ref_path.parent
        full_rec = profile_dir / "full_recording.wav"
        self.current_raw_recording = full_rec if full_rec.exists() else ref_path

        refs_dir = profile_dir / "refs"
        self.current_cleaned_clips = (
            sorted(refs_dir.glob("*.wav"))
            if refs_dir.exists()
            else ([ref_path] if ref_path.exists() else [])
        )
        self.current_source_files = list(self.current_cleaned_clips)

        self.btn_play_current_ref.setEnabled(ref_path.exists())
        self.btn_play_full_comp.setEnabled(self.current_raw_recording.exists())
        self.btn_quick_to_ft.setEnabled(bool(self.current_source_files))
        self.lbl_ref_status.setText(
            f"Голос «{p['name']}» готов к работе! Нажмите «Сохранить голос и сразу озвучить текст»."
        )

        self._update_reference_quality_indicator(ref_path if ref_path.exists() else None)
        self._populate_emotions_table(p.get("emotion_buckets", []))
        self._load_profile_dataset(p)

    def _populate_emotions_table(self, buckets: List[Dict]) -> None:
        self.emotions_table.setRowCount(len(buckets))
        for row, b in enumerate(buckets):
            star = "★ " if b.get("is_default") else ""
            cat_item = QTableWidgetItem(f"{star}{b['category_name']}")
            cat_item.setData(Qt.UserRole, b)
            cat_item.setFlags(cat_item.flags() & ~Qt.ItemIsEditable)

            dur_item = QTableWidgetItem(f"{float(b.get('duration_sec') or 0.0):.1f} с")
            dur_item.setFlags(dur_item.flags() & ~Qt.ItemIsEditable)

            txt_item = QTableWidgetItem(b.get("ref_text", ""))
            txt_item.setFlags(txt_item.flags() & ~Qt.ItemIsEditable)

            self.emotions_table.setItem(row, 0, cat_item)
            self.emotions_table.setItem(row, 1, dur_item)
            self.emotions_table.setItem(row, 2, txt_item)

            w = QWidget()
            hl = QHBoxLayout(w)
            hl.setContentsMargins(2, 2, 2, 2)
            hl.setSpacing(4)
            btn_p = QPushButton(app_icon("play"), "")
            btn_p.setToolTip(f"Прослушать эталон категории «{b['category_name']}»")
            btn_p.clicked.connect(
                lambda checked=False, path_s=b["ref_audio_path"], cname=b["category_name"]: self.audio_ctrl.toggle_play(
                    Path(path_s), title_label=f"{self.input_profile_name.text()} [{cname}]"
                )
            )
            hl.addWidget(btn_p)

            if not b.get("is_default"):
                btn_del = QPushButton(app_icon("trash", "#f1949b"), "")
                btn_del.setObjectName("dangerBtn")
                btn_del.setToolTip("Удалить категорию эмоции")
                btn_del.clicked.connect(lambda checked=False, bid=b["id"]: self._delete_emotion_bucket(bid))
                hl.addWidget(btn_del)
            self.emotions_table.setCellWidget(row, 3, w)

    def _on_emotion_row_clicked(self, item: QTableWidgetItem) -> None:
        row = item.row()
        b = self.emotions_table.item(row, 0).data(Qt.UserRole)
        if not b:
            return
        cat_name = b["category_name"]
        idx = self.combo_emotion_cat.findText(cat_name)
        if idx < 0:
            self.combo_emotion_cat.addItem(cat_name)
            idx = self.combo_emotion_cat.count() - 1
        self.combo_emotion_cat.setCurrentIndex(idx)
        self.chk_make_default_emo.setChecked(bool(b.get("is_default")))

        p = Path(b["ref_audio_path"])
        if p.exists():
            self.current_ref_audio = p
            self.current_ref_dur = float(b.get("duration_sec") or 0.0)
            self.input_ref_text.setPlainText(b.get("ref_text", ""))
            self.btn_play_current_ref.setEnabled(True)
            self._update_reference_quality_indicator(p)
            if self.audio_ctrl.transport_bar:
                self.audio_ctrl.transport_bar.set_loaded_file(p, f"{self.input_profile_name.text()} [{cat_name}]")

    def _delete_emotion_bucket(self, bucket_id: int) -> None:
        self.db.delete_emotion_bucket(bucket_id)
        if self.current_profile_id:
            p = self.db.get_profile_by_id(self.current_profile_id)
            if p:
                self._populate_emotions_table(p.get("emotion_buckets", []))
        self.refresh_profiles_list()
        self.profiles_updated.emit()

    def _add_custom_emotion_category(self) -> None:
        text, ok = QInputDialog.getText(
            self,
            "Новая категория эмоции",
            "Введите название категории (например: По рации, Смех, Сарказм):",
        )
        if ok and text.strip():
            clean = text.strip()
            if self.combo_emotion_cat.findText(clean) < 0:
                self.combo_emotion_cat.addItem(clean)
            self.combo_emotion_cat.setCurrentText(clean)

    def _open_multi_recorder_dialog(self) -> None:
        self.audio_ctrl.stop()
        dlg = MultiClipRecorderDialog(recorder=self.recorder, parent=self)
        dlg.exec()
        saved_files = dlg.get_saved_files()
        if saved_files:
            self.last_recorded_folder = dlg.target_folder_path
            if dlg.result_mode in ("profile", "send"):
                self.current_source_files = list(saved_files)
                if not self.input_profile_name.text().strip():
                    self.input_profile_name.setText(dlg.target_folder_path.name)
                self._process_reference_files(
                    self.current_source_files,
                    auto_open_trainer=(dlg.result_mode == "send"),
                )

    def _import_reference_files(self, append: bool = False) -> None:
        self.audio_ctrl.stop()
        start_dir = (
            str(self.last_recorded_folder)
            if (self.last_recorded_folder and self.last_recorded_folder.exists())
            else str(BASE_DIR)
        )
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите аудиофайлы с образцом голоса",
            start_dir,
            "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a)",
        )
        if not files:
            return
        new_paths = [Path(f) for f in files if Path(f).exists()]
        if not self.input_profile_name.text().strip() and new_paths:
            self.input_profile_name.setText(new_paths[0].stem[:28])

        if append and self.current_source_files:
            existing = {p.resolve() for p in self.current_source_files if p.exists()}
            for np_p in new_paths:
                if np_p.resolve() not in existing:
                    self.current_source_files.append(np_p)
        else:
            self.current_source_files = new_paths

        self._process_reference_files(self.current_source_files, auto_open_trainer=False)

    def _process_reference_files(self, file_paths: List[Path], auto_open_trainer: bool = False) -> None:
        self._pending_auto_open_trainer = auto_open_trainer
        self.btn_save_profile.setEnabled(False)
        self.btn_save_and_speak.setEnabled(False)
        self.btn_send_to_finetune.setEnabled(False)
        self.btn_quick_to_ft.setEnabled(False)
        ts = int(time.time() * 1000)

        task_key = f"ref_{ts}"
        self._current_ref_task_key = task_key
        self.sys_task_started.emit(
            task_key,
            f"Подготовка и распознавание эталона ({len(file_paths)} файл.)",
            None,
        )

        target_ref_path = TEMP_DIR / f"ref_clean_{ts}.wav"
        target_full_path = TEMP_DIR / f"full_comp_{ts}.wav"
        clips_dir = TEMP_DIR / f"clips_{ts}"
        temp_batch = {target_ref_path, target_full_path, clips_dir}
        self._unsaved_temp_artifacts.update(temp_batch)
        if self.current_profile_id is not None:
            self._profile_temp_artifacts.setdefault(self.current_profile_id, set()).update(temp_batch)

        worker = TranscribeRefWorker(
            source_files=file_paths,
            target_ref_path=target_ref_path,
            target_full_path=target_full_path,
            clips_dir=clips_dir,
            keep_full_audio=self.chk_keep_full_ref.isChecked(),
            isolate_vocals=self.chk_vocal_isolation.isChecked(),
            whisper_size=self.db.get_setting("whisper_size", "small"),
        )
        self._last_ref_worker = worker
        self._active_workers.append(worker)

        def _on_status(msg: str) -> None:
            self.lbl_ref_status.setText(msg)
            self.sys_task_updated.emit(task_key, 50, msg)

        worker.status_update.connect(_on_status)
        worker.finished_ok.connect(self._on_ref_transcribed)
        worker.failed.connect(self._on_ref_failed)
        worker.finished.connect(
            lambda: self._active_workers.remove(worker) if worker in self._active_workers else None
        )
        worker.start()

    @Slot(str, str, object, str, float, float)
    def _on_ref_transcribed(
        self,
        best_ref_path: str,
        full_comp_path: str,
        saved_clips: List[str],
        transcript: str,
        ref_dur: float,
        full_dur: float,
    ) -> None:
        self.btn_save_profile.setEnabled(True)
        self.btn_save_and_speak.setEnabled(True)
        self.btn_send_to_finetune.setEnabled(True)
        self.btn_quick_to_ft.setEnabled(True)
        self.btn_play_current_ref.setEnabled(True)
        self.btn_play_full_comp.setEnabled(True)

        self.current_ref_audio = Path(best_ref_path)
        self.current_raw_recording = Path(full_comp_path)
        self.current_ref_dur = ref_dur
        self.current_cleaned_clips = [Path(p) for p in saved_clips]

        self.input_ref_text.setPlainText(transcript)
        quality_report = getattr(self._last_ref_worker, "last_quality_report", None)
        self._update_reference_quality_indicator(self.current_ref_audio, precomputed_report=quality_report)
        if self.audio_ctrl.transport_bar:
            self.audio_ctrl.transport_bar.set_loaded_file(self.current_ref_audio, "Образец голоса")

        task_key = getattr(self, "_current_ref_task_key", "")
        if task_key:
            self.sys_task_finished.emit(
                task_key,
                True,
                f"Эталон готов ({ref_dur:.1f} сек из {full_dur:.1f} сек)",
                "",
            )

        if full_dur > ref_dur + 3.0:
            self.lbl_ref_status.setText(
                f"Из вашей записи ({full_dur:.1f} сек) выбран лучший чистый фрагмент ({ref_dur:.1f} сек) для быстрого клонирования! "
                f"Чтобы нарезать все {full_dur:.0f} сек на сэмплы для обучения, нажмите «Нарезать весь файл в Датасет»."
            )
        else:
            self.lbl_ref_status.setText(
                f"Образец готов ({ref_dur:.1f} сек)! Нажмите «Сохранить голос и сразу озвучить текст»."
            )

        if getattr(self, "_pending_auto_open_trainer", False):
            self._pending_auto_open_trainer = False
            self.pro_box.set_expanded(True)
            self._send_current_files_to_finetune()

    @Slot(str)
    def _on_ref_failed(self, err: str) -> None:
        self._pending_auto_open_trainer = False
        self.btn_save_profile.setEnabled(True)
        self.btn_save_and_speak.setEnabled(True)
        self.btn_send_to_finetune.setEnabled(True)
        full_log = getattr(self._last_ref_worker, "last_error_log", "") or err
        task_key = getattr(self, "_current_ref_task_key", "")
        if task_key:
            self.sys_task_finished.emit(task_key, False, err, full_log)
        first_line = err.splitlines()[0] if err else "Ошибка"
        self.lbl_ref_status.setText(f"Ошибка: {first_line}")
        self._show_error("Ошибка обработки аудио эталона", err, full_log)

    def _play_current_ref_prompt(self) -> None:
        if self.current_ref_audio and self.current_ref_audio.exists():
            self.audio_ctrl.toggle_play(
                self.current_ref_audio,
                button=self.btn_play_current_ref,
                default_text="Прослушать образец",
                title_label=f"Эталон [{self.combo_emotion_cat.currentText()}]",
            )

    def _play_current_full_comp(self) -> None:
        target = (
            self.current_raw_recording
            if (self.current_raw_recording and self.current_raw_recording.exists())
            else self.current_ref_audio
        )
        if target and target.exists():
            self.audio_ctrl.toggle_play(
                target,
                button=self.btn_play_full_comp,
                default_text="Вся склейка",
                title_label="Полная склейка профиля",
            )

    def _auto_fill_ref_from_dataset(self, ds_dir: Path) -> bool:
        best_item = self.trainer.pick_best_dataset_reference(ds_dir)
        if not best_item or not best_item.wav_path.exists():
            return False
        self.current_ref_audio = best_item.wav_path
        self.current_ref_dur = best_item.duration_sec
        self.input_ref_text.setPlainText(best_item.transcript)
        self.btn_play_current_ref.setEnabled(True)
        self._update_reference_quality_indicator(best_item.wav_path)
        return True

    def save_profile_and_bucket(self, silent: bool = False) -> Optional[Dict]:
        self.audio_ctrl.stop()
        name = self.input_profile_name.text().strip()
        if not name:
            name = f"Мой_голос_{int(time.time()) % 10000}"
            self.input_profile_name.setText(name)

        if (not self.current_ref_audio or not self.current_ref_audio.exists()) and self.current_dataset_dir:
            self._auto_fill_ref_from_dataset(self.current_dataset_dir)

        ref_text = self.input_ref_text.toPlainText().strip() or "Привет, это образец моего голоса."
        if not self.current_ref_audio or not self.current_ref_audio.exists():
            if not silent:
                QMessageBox.warning(self, "Внимание", "Сначала выберите аудиофайл в Шаге 2 или создайте датасет.")
            return None

        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
        profile_dir = PROFILES_DIR / safe_name
        profile_dir.mkdir(parents=True, exist_ok=True)

        emo_cat = self.combo_emotion_cat.currentText().strip() or DEFAULT_EMOTION_CATEGORIES[0]
        safe_emo = "".join(c if c.isalnum() or c in "_-" else "_" for c in emo_cat)
        emo_dir = profile_dir / "emotions"
        emo_dir.mkdir(parents=True, exist_ok=True)
        bucket_wav_path = safe_copy_file(self.current_ref_audio, emo_dir / f"emo_{safe_emo}.wav")

        description = self.input_profile_description.text().strip()
        make_def = self.chk_make_default_emo.isChecked()
        existing = self.db.get_profile_by_name(name)

        if existing is None:
            main_ref = safe_copy_file(self.current_ref_audio, profile_dir / "reference.wav")
            prof_id = self.db.add_profile(
                name=name,
                ref_audio_path=str(main_ref),
                ref_text=ref_text,
                description=description,
                default_emotion=emo_cat,
            )
            make_def = True
        else:
            prof_id = int(existing["id"])
            if make_def:
                main_ref = safe_copy_file(self.current_ref_audio, profile_dir / "reference.wav")
                self.db.update_profile_ref(prof_id, str(main_ref), ref_text, description=description)
            else:
                self.db.update_profile_description(prof_id, description)

        if self.current_raw_recording and self.current_raw_recording.exists():
            safe_copy_file(self.current_raw_recording, profile_dir / "full_recording.wav")

        if self.current_cleaned_clips:
            refs_dir = profile_dir / "refs"
            refs_dir.mkdir(parents=True, exist_ok=True)
            for idx, cl_p in enumerate(self.current_cleaned_clips):
                if cl_p.exists():
                    dst_c = refs_dir / f"source_{idx + 1:03d}.wav"
                    safe_copy_file(cl_p, dst_c)
                    txt_s = cl_p.with_suffix(".txt")
                    if txt_s.exists():
                        safe_copy_file(txt_s, dst_c.with_suffix(".txt"))

        self.db.set_emotion_bucket(
            profile_id=prof_id,
            category_name=emo_cat,
            ref_audio_path=str(bucket_wav_path),
            ref_text=ref_text,
            duration_sec=self.current_ref_dur,
            make_default=make_def,
        )
        if self.current_dataset_dir:
            self.db.update_profile_dataset_dir(prof_id, str(self.current_dataset_dir))

        if self._unsaved_temp_artifacts:
            self._profile_temp_artifacts.setdefault(prof_id, set()).update(self._unsaved_temp_artifacts)
            self._unsaved_temp_artifacts.clear()

        self.refresh_profiles_list(select_name=name, populate_editor=True)
        self.profiles_updated.emit()

        if not silent:
            self.lbl_ref_status.setText(f"Голос «{name}» успешно сохранён в библиотеку!")
        return self.db.get_profile_by_id(prof_id)

    def _play_selected_profile_ref(self) -> None:
        item = self.profiles_list.currentItem()
        if not item:
            return
        p = item.data(Qt.UserRole)
        path = Path(p["ref_audio_path"])
        if path.exists():
            self.audio_ctrl.toggle_play(
                path, button=self.btn_play_selected, default_text="Слушать", title_label=p["name"]
            )

    @staticmethod
    def _safe_resolve(path_like: Any) -> Optional[Path]:
        if not path_like:
            return None
        s = str(path_like).strip()
        if not s:
            return None
        try:
            return Path(s).resolve()
        except Exception:
            return None

    @staticmethod
    def _is_strict_subpath(target: Path, allowed_roots: Tuple[Path, ...], protected_roots: Set[Path]) -> bool:
        if target in protected_roots:
            return False
        return any(root in target.parents for root in allowed_roots)

    @staticmethod
    def _is_inside_shared_model_cache(target: Path) -> bool:
        shared_roots = (
            HF_CACHE_DIR.resolve(),
            TORCH_CACHE_DIR.resolve(),
            TTS_CACHE_DIR.resolve(),
        )
        if target in shared_roots or any(root in target.parents for root in shared_roots):
            return True
        models_root = MODELS_DIR.resolve()
        if models_root in target.parents:
            try:
                rel_first = target.relative_to(models_root).parts[0]
                if rel_first.startswith("models--") or rel_first in (".hf_cache", ".torch_cache", "coqui_xtts"):
                    return True
            except Exception:
                pass
        return False

    def _delete_selected_profile(self) -> None:
        item = self.profiles_list.currentItem()
        if not item:
            return
        item_data = item.data(Qt.UserRole) or {}
        profile_id = int(item_data.get("id", 0))
        if not profile_id:
            return

        if (
            (self._last_ds_worker is not None and self._last_ds_worker.isRunning())
            or (self._last_ft_worker is not None and self._last_ft_worker.isRunning())
        ):
            QMessageBox.warning(
                self,
                "Выполняется задача",
                "Сначала остановите подготовку датасета или обучение Fine-Tuning, прежде чем удалять профиль.",
            )
            return

        p = self.db.get_profile_by_id(profile_id) or item_data
        profile_name = str(p.get("name") or f"ID {profile_id}")

        ans = QMessageBox.question(
            self,
            "Полное безвозвратное удаление профиля",
            f"Безвозвратно удалить голосовой профиль «{profile_name}»?\n\n"
            "Будут физически удалены:\n"
            "• файлы эталонов и категорий эмоций профиля;\n"
            "• папка с нарезанным датасетом (dataset_dir);\n"
            "• чекпоинт дообучения (finetuned_ckpt_path);\n"
            "• все связанные временные файлы и кэш.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return

        self.audio_ctrl.stop()

        profiles_root = PROFILES_DIR.resolve()
        datasets_root = DATASETS_DIR.resolve()
        models_root = MODELS_DIR.resolve()
        data_root = DATA_DIR.resolve()
        temp_root = TEMP_DIR.resolve()
        protected_roots: Set[Path] = {
            BASE_DIR.resolve(),
            data_root,
            profiles_root,
            datasets_root,
            models_root,
            temp_root,
            HF_CACHE_DIR.resolve(),
            TORCH_CACHE_DIR.resolve(),
            TTS_CACHE_DIR.resolve(),
        }

        # Учитываем пути других профилей, чтобы случайно не задеть общие ресурсы
        other_profile_dirs: Set[Path] = set()
        other_dataset_dirs: Set[Path] = set()
        other_ckpt_paths: Set[Path] = set()
        for other in self.db.get_profiles():
            if int(other.get("id", -1)) == profile_id:
                continue
            o_ref = self._safe_resolve(other.get("ref_audio_path"))
            if o_ref is not None:
                other_profile_dirs.add(o_ref.parent)
            o_ds = self._safe_resolve(other.get("dataset_dir"))
            if o_ds is not None:
                other_dataset_dirs.add(o_ds)
            o_ckpt = self._safe_resolve(other.get("finetuned_ckpt_path"))
            if o_ckpt is not None:
                other_ckpt_paths.add(o_ckpt)

        dirs_to_delete: Set[Path] = set()
        files_to_delete: Set[Path] = set()
        temp_targets: Set[Path] = set()
        profile_ref_paths: List[Path] = []
        ref_text_pairs: List[Tuple[Path, str]] = []

        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in profile_name)

        # 1. Папка профиля и файлы эталонов / эмоций
        ref_p = self._safe_resolve(p.get("ref_audio_path"))
        if ref_p is not None:
            profile_ref_paths.append(ref_p)
            ref_text_pairs.append((ref_p, str(p.get("ref_text") or "")))
            if (
                self._is_strict_subpath(ref_p.parent, (profiles_root,), protected_roots)
                and ref_p.parent not in other_profile_dirs
            ):
                dirs_to_delete.add(ref_p.parent)

        if safe_name:
            default_prof_dir = self._safe_resolve(PROFILES_DIR / safe_name)
            if (
                default_prof_dir is not None
                and default_prof_dir.exists()
                and default_prof_dir.is_dir()
                and self._is_strict_subpath(default_prof_dir, (profiles_root,), protected_roots)
                and default_prof_dir not in other_profile_dirs
            ):
                dirs_to_delete.add(default_prof_dir)

        for bucket in p.get("emotion_buckets") or []:
            b_ref = self._safe_resolve(bucket.get("ref_audio_path"))
            if b_ref is not None:
                profile_ref_paths.append(b_ref)
                ref_text_pairs.append((b_ref, str(bucket.get("ref_text") or p.get("ref_text") or "")))
                if b_ref.is_file() and self._is_strict_subpath(b_ref, (profiles_root,), protected_roots):
                    files_to_delete.add(b_ref)

        # 2. Папка нарезки датасета (dataset_dir)
        dataset_candidates: List[Optional[Path]] = [
            self._safe_resolve(p.get("dataset_dir")),
            self._safe_resolve(VoiceTrainerPipeline.get_dataset_dir_for_profile(profile_name)),
        ]
        for ds_cand in dataset_candidates:
            if ds_cand is None or not ds_cand.exists() or not ds_cand.is_dir():
                continue
            if ds_cand in other_dataset_dirs or ds_cand in protected_roots:
                continue
            if self._is_strict_subpath(ds_cand, (datasets_root, profiles_root), protected_roots):
                dirs_to_delete.add(ds_cand)
            elif (
                self._is_strict_subpath(ds_cand, (data_root,), protected_roots)
                and not self._is_inside_shared_model_cache(ds_cand)
                and models_root not in ds_cand.parents
                and (ds_cand / "metadata.csv").exists()
            ):
                dirs_to_delete.add(ds_cand)

        # 3. Чекпоинт дообучения (finetuned_ckpt_path) и локальный vocab (если не системный кэш)
        ckpt_p = self._safe_resolve(p.get("finetuned_ckpt_path"))
        ckpt_cleanup_parent: Optional[Path] = None
        if ckpt_p is not None and ckpt_p not in other_ckpt_paths:
            if ckpt_p.exists() and not self._is_inside_shared_model_cache(ckpt_p):
                if ckpt_p.is_file():
                    files_to_delete.add(ckpt_p)
                    ckpt_cleanup_parent = ckpt_p.parent
                elif ckpt_p.is_dir() and self._is_strict_subpath(
                    ckpt_p, (profiles_root, datasets_root, models_root), protected_roots
                ):
                    dirs_to_delete.add(ckpt_p)

        vocab_p = self._safe_resolve(p.get("finetuned_vocab_path"))
        if vocab_p is not None and vocab_p.exists() and vocab_p.is_file():
            if not self._is_inside_shared_model_cache(vocab_p):
                vocab_in_own_scope = (
                    (ckpt_cleanup_parent is not None and vocab_p.parent == ckpt_cleanup_parent)
                    or any(d in vocab_p.parents for d in dirs_to_delete)
                    or self._is_strict_subpath(vocab_p, (profiles_root, datasets_root), protected_roots)
                )
                if vocab_in_own_scope:
                    files_to_delete.add(vocab_p)

        # 4. Предвычисление хэшей f5_prompt_*.wav в TEMP_DIR до удаления исходных эталонов
        for rp, rtxt in ref_text_pairs:
            try:
                if rp.exists():
                    mtime = rp.stat().st_mtime
                    cache_key = f"{rp}::{mtime}::{rtxt}"
                    key_hash = hashlib.sha1(cache_key.encode("utf-8", errors="ignore")).hexdigest()[:12]
                    prompt_tmp = temp_root / f"f5_prompt_{key_hash}.wav"
                    if prompt_tmp.exists():
                        temp_targets.add(prompt_tmp)
            except Exception:
                pass

        # 5. Очистка кэша синтезатора и выгрузка дообученного чекпоинта из VRAM (снятие блокировки файлов на Windows)
        if hasattr(self.synthesizer, "cleanup_profile_cache"):
            try:
                self.synthesizer.cleanup_profile_cache(
                    p,
                    extra_paths=list(dirs_to_delete) + profile_ref_paths,
                )
            except Exception:
                pass

        # 6. Сбор всех временных файлов этого профиля в TEMP_DIR
        for tracked_p in self._profile_temp_artifacts.pop(profile_id, set()):
            res_t = self._safe_resolve(tracked_p)
            if res_t is not None and self._is_strict_subpath(res_t, (temp_root,), protected_roots):
                temp_targets.add(res_t)

        if self.current_profile_id == profile_id:
            editor_temp_candidates: List[Optional[Path]] = [
                self.current_ref_audio,
                self.current_raw_recording,
                *self.current_cleaned_clips,
            ]
            for cand in editor_temp_candidates:
                res_c = self._safe_resolve(cand)
                if res_c is not None and self._is_strict_subpath(res_c, (temp_root,), protected_roots):
                    temp_targets.add(res_c)
                    if (
                        res_c.parent != temp_root
                        and res_c.parent.name.startswith("clips_")
                        and self._is_strict_subpath(res_c.parent, (temp_root,), protected_roots)
                    ):
                        temp_targets.add(res_c.parent)

        if temp_root.exists():
            # Очищаем слоты воспроизведения плеера, чтобы там не осталась копия удаляемого голоса
            for slot_p in temp_root.glob("_playback_*_slot_*"):
                res_s = self._safe_resolve(slot_p)
                if res_s is not None and self._is_strict_subpath(res_s, (temp_root,), protected_roots):
                    temp_targets.add(res_s)

            # Кэш чанков синтеза этого профиля
            for cache_d in temp_root.glob(f"synth_cache_p{profile_id}_*"):
                res_cd = self._safe_resolve(cache_d)
                if res_cd is not None and self._is_strict_subpath(res_cd, (temp_root,), protected_roots):
                    temp_targets.add(res_cd)

            # Явно помеченные временные файлы профиля по ID или безопасному уникальному имени
            safe_low = safe_name.lower()
            name_pattern = (
                re.compile(rf"(?:^|[_\-\s]){re.escape(safe_low)}(?:$|[_\-\s\.])")
                if (len(safe_low) >= 4 and safe_low not in _GENERIC_TEMP_TOKENS)
                else None
            )
            for entry in temp_root.iterdir():
                ename = entry.name.lower()
                if (
                    f"profile_{profile_id}_" in ename
                    or f"_p{profile_id}_" in ename
                    or (name_pattern is not None and name_pattern.search(ename))
                ):
                    res_e = self._safe_resolve(entry)
                    if res_e is not None and self._is_strict_subpath(res_e, (temp_root,), protected_roots):
                        temp_targets.add(res_e)

        # Если нижний плеер сейчас держит файл удаляемого профиля или TEMP_DIR — сбрасываем плеер
        if self.audio_ctrl.transport_bar is not None and self.audio_ctrl.transport_bar.current_file is not None:
            loaded_res = self._safe_resolve(self.audio_ctrl.transport_bar.current_file)
            if loaded_res is not None:
                loaded_belongs = (
                    loaded_res in files_to_delete
                    or loaded_res in temp_targets
                    or any(d == loaded_res or d in loaded_res.parents for d in dirs_to_delete)
                    or any(t == loaded_res or t in loaded_res.parents for t in temp_targets)
                )
                if loaded_belongs and hasattr(self.audio_ctrl.transport_bar, "clear_loaded_file"):
                    self.audio_ctrl.transport_bar.clear_loaded_file()

        # 7. Физическое удаление файлов и директорий с отчётом о возможных блокировках
        failed_deletions: List[str] = []

        for f_path in sorted(files_to_delete):
            try:
                if f_path.exists() and f_path.is_file():
                    f_path.unlink()
            except Exception as exc:
                failed_deletions.append(f"{f_path} ({exc})")

        for t_path in sorted(temp_targets, key=lambda x: len(str(x)), reverse=True):
            try:
                if not t_path.exists():
                    continue
                if t_path.is_dir():
                    shutil.rmtree(t_path)
                else:
                    t_path.unlink()
            except Exception as exc:
                failed_deletions.append(f"{t_path} ({exc})")

        for d_path in sorted(dirs_to_delete, key=lambda x: len(str(x)), reverse=True):
            try:
                if d_path.exists() and d_path.is_dir():
                    shutil.rmtree(d_path)
            except Exception as exc:
                failed_deletions.append(f"{d_path} ({exc})")

        # Удаляем опустевшую папку чекпоинта (если это безопасная вложенная подпапка)
        if (
            ckpt_cleanup_parent is not None
            and ckpt_cleanup_parent.exists()
            and ckpt_cleanup_parent.is_dir()
            and not self._is_inside_shared_model_cache(ckpt_cleanup_parent)
            and self._is_strict_subpath(
                ckpt_cleanup_parent, (profiles_root, datasets_root, models_root), protected_roots
            )
        ):
            try:
                if not any(ckpt_cleanup_parent.iterdir()):
                    ckpt_cleanup_parent.rmdir()
            except Exception:
                pass

        gc.collect()

        # 8. Удаление записи из БД и обновление UI
        self.db.delete_profile(profile_id)
        self.refresh_profiles_list()
        self.reset_editor_to_new()
        self.profiles_updated.emit()

        if failed_deletions:
            details = "\n".join(failed_deletions[:8])
            more = f"\n... и ещё {len(failed_deletions) - 8}" if len(failed_deletions) > 8 else ""
            QMessageBox.warning(
                self,
                "Удаление завершено с предупреждением",
                f"Профиль «{profile_name}» удалён из базы данных, но часть файлов оказалась занята системой "
                f"и не смогла быть удалена сразу:\n\n{details}{more}",
            )
        else:
            self.lbl_ref_status.setText(
                f"Профиль «{profile_name}», его датасет, чекпоинты и временный кэш полностью удалены."
            )

    def _export_selected_vprofile(self) -> None:
        item = self.profiles_list.currentItem()
        if not item:
            QMessageBox.information(self, "Экспорт", "Сначала выберите голос в списке слева.")
            return
        p = item.data(Qt.UserRole)
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспортировать голосовой профиль (.vprofile)",
            f"{p['name']}.vprofile",
            "VoiceClone Profile (*.vprofile)",
        )
        if not save_path:
            return
        try:
            out = ProfilePackager.export_profile(self.db, int(p["id"]), Path(save_path), include_finetuned=True)
            QMessageBox.information(self, "Экспорт завершён", f"Профиль упакован в файл:\n{out}")
        except Exception as exc:
            summary, full_log = format_exception_report("Экспорт профиля .vprofile", exc)
            self._show_error("Ошибка экспорта профиля", summary, full_log)

    def _import_vprofile_archive(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл голосового профиля (.vprofile)",
            "",
            "VoiceClone Profile (*.vprofile *.zip)",
        )
        if not file_path:
            return
        try:
            _, imported_name = ProfilePackager.import_profile(self.db, Path(file_path))
            self.refresh_profiles_list(select_name=imported_name, populate_editor=True)
            self.profiles_updated.emit()
            QMessageBox.information(self, "Импорт успешен", f"Голос «{imported_name}» добавлен в список!")
        except Exception as exc:
            summary, full_log = format_exception_report("Импорт архива профиля .vprofile", exc)
            self._show_error("Ошибка импорта профиля", summary, full_log)

    def _send_current_files_to_finetune(self) -> None:
        self.pro_box.set_expanded(True)
        self.inner_tabs.setCurrentIndex(1)

        train_files: List[Path] = []
        if self.current_cleaned_clips:
            train_files = [p for p in self.current_cleaned_clips if p.exists()]
        elif self.current_raw_recording and self.current_raw_recording.exists():
            train_files = [self.current_raw_recording]
        elif self.current_source_files:
            train_files = [p for p in self.current_source_files if p.exists()]

        if not train_files:
            QMessageBox.information(
                self, "Выбор файлов", "Выберите аудиофайлы для нарезки датасета."
            )
            self._prepare_dataset_dialog(append=False)
            return

        if not self.input_profile_name.text().strip():
            self.input_profile_name.setText(train_files[0].stem[:28])

        self._run_dataset_worker(self.input_profile_name.text().strip(), train_files, append=False)

    def _load_profile_dataset(self, profile: Dict) -> None:
        ds_str = profile.get("dataset_dir", "")
        cand = Path(ds_str) if ds_str else VoiceTrainerPipeline.get_dataset_dir_for_profile(profile["name"])
        if (cand / "metadata.csv").exists():
            items = self.trainer.load_metadata(cand)
            self.current_dataset_dir = cand
            self._populate_dataset_table(items)
        else:
            self.current_dataset_dir = None
            self.dataset_table.setRowCount(0)
            self.lbl_dataset_summary.setText("Сэмплов: 0 | Длительность: 0.0 сек")

    def _populate_dataset_table(self, items: List[DatasetItem]) -> None:
        self.dataset_table.setRowCount(len(items))
        total_dur = 0.0
        for row, it in enumerate(items):
            total_dur += it.duration_sec
            n_item = QTableWidgetItem(it.wav_name)
            n_item.setFlags(n_item.flags() & ~Qt.ItemIsEditable)
            n_item.setData(Qt.UserRole, str(it.wav_path))

            d_item = QTableWidgetItem(f"{it.duration_sec:.2f}")
            d_item.setFlags(d_item.flags() & ~Qt.ItemIsEditable)

            t_item = QTableWidgetItem(it.transcript)
            self.dataset_table.setItem(row, 0, n_item)
            self.dataset_table.setItem(row, 1, d_item)
            self.dataset_table.setItem(row, 2, t_item)
        self.lbl_dataset_summary.setText(f"Сэмплов: {len(items)} | Длительность: {total_dur:.1f} сек")

    def _prepare_dataset_dialog(self, append: bool = False) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите аудиофайлы для обучающего датасета (можно длинную запись / аудиокнигу)",
            str(BASE_DIR),
            "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a)",
        )
        if not files:
            return
        paths = [Path(f) for f in files if Path(f).exists()]
        if not self.input_profile_name.text().strip() and paths:
            self.input_profile_name.setText(paths[0].stem[:28])
        self._run_dataset_worker(self.input_profile_name.text().strip(), paths, append=append)

    def _prepare_dataset_from_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с аудиофайлами реплик", str(BASE_DIR))
        if not folder:
            return
        found = sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
        if not found:
            QMessageBox.warning(self, "Пусто", "В выбранной папке не найдено аудиофайлов.")
            return
        if not self.input_profile_name.text().strip():
            self.input_profile_name.setText(Path(folder).name[:28])
        self._run_dataset_worker(self.input_profile_name.text().strip(), found, append=False)

    def _run_dataset_worker(self, profile_name: str, files: List[Path], append: bool = False) -> None:
        if append and self.current_dataset_dir and self.dataset_table.rowCount() > 0:
            self._save_dataset_table_edits()
        self.audio_ctrl.stop()
        self.synthesizer.unload_all()
        self.trainer.asr.set_model_size(self.db.get_setting("whisper_size", "small"))

        self.btn_ds_select_files.setEnabled(False)
        self.btn_ds_append_files.setEnabled(False)
        self.btn_ds_select_folder.setEnabled(False)
        self.btn_ds_stop.setEnabled(True)
        self.btn_start_ft.setEnabled(False)

        task_key = f"ds_{int(time.time() * 1000)}"
        self._current_ds_task_key = task_key
        self.sys_task_started.emit(
            task_key,
            f"Нарезка и распознавание датасета «{profile_name}»",
            self.trainer.request_stop,
        )

        worker = DatasetPrepWorker(
            trainer=self.trainer,
            profile_name=profile_name,
            files=files,
            apply_accents=self.chk_ds_accents.isChecked(),
            group_short_clips=self.chk_ds_group_short.isChecked(),
            append_existing=append,
            isolate_vocals=self.chk_ds_isolation.isChecked(),
        )
        self._last_ds_worker = worker
        self._active_workers.append(worker)
        worker.progress.connect(self._on_ds_progress)
        worker.finished_ok.connect(self._on_ds_ready)
        worker.failed.connect(self._on_ds_failed)
        worker.finished.connect(
            lambda: self._active_workers.remove(worker) if worker in self._active_workers else None
        )
        worker.start()

    @Slot(int, int, str)
    def _on_ds_progress(self, cur: int, tot: int, msg: str) -> None:
        self.ft_progress.setMaximum(max(1, tot))
        self.ft_progress.setValue(cur)
        self.ft_log.appendPlainText(msg)
        pct = int((cur / max(1, tot)) * 100)
        task_key = getattr(self, "_current_ds_task_key", "")
        if task_key:
            self.sys_task_updated.emit(task_key, pct, msg)

    @Slot(str, object)
    def _on_ds_ready(self, ds_dir: str, items: List[DatasetItem]) -> None:
        self.btn_ds_select_files.setEnabled(True)
        self.btn_ds_append_files.setEnabled(True)
        self.btn_ds_select_folder.setEnabled(True)
        self.btn_ds_stop.setEnabled(False)
        self.btn_start_ft.setEnabled(True)
        self.current_dataset_dir = Path(ds_dir)
        self._populate_dataset_table(items)

        if not self.current_ref_audio or not self.current_ref_audio.exists():
            if self._auto_fill_ref_from_dataset(self.current_dataset_dir):
                self.save_profile_and_bucket(silent=True)

        if self.current_profile_id:
            self.db.update_profile_dataset_dir(self.current_profile_id, ds_dir)

        msg = f"Датасет готов ({len(items)} сэмплов)."
        self.ft_log.appendPlainText(msg)
        task_key = getattr(self, "_current_ds_task_key", "")
        if task_key:
            self.sys_task_finished.emit(task_key, True, msg, "")

    @Slot(str)
    def _on_ds_failed(self, err: str) -> None:
        self.btn_ds_select_files.setEnabled(True)
        self.btn_ds_append_files.setEnabled(True)
        self.btn_ds_select_folder.setEnabled(True)
        self.btn_ds_stop.setEnabled(False)
        self.btn_start_ft.setEnabled(True)
        full_log = getattr(self._last_ds_worker, "last_error_log", "") or err
        task_key = getattr(self, "_current_ds_task_key", "")
        if task_key:
            self.sys_task_finished.emit(task_key, False, err, full_log)
        self._show_error("Ошибка подготовки датасета", err, full_log)

    def _play_selected_dataset_sample(self) -> None:
        row = self.dataset_table.currentRow()
        if row < 0:
            return
        wav_p = self.dataset_table.item(row, 0).data(Qt.UserRole)
        if wav_p and Path(wav_p).exists():
            self.audio_ctrl.toggle_play(Path(wav_p), button=self.btn_play_sample, default_text="Прослушать")

    def _set_selected_dataset_sample_as_ref(self) -> None:
        row = self.dataset_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Выбор сэмпла", "Кликните по нужному сэмплу в таблице.")
            return
        wav_p = Path(self.dataset_table.item(row, 0).data(Qt.UserRole))
        dur = float(self.dataset_table.item(row, 1).text())
        txt = self.dataset_table.item(row, 2).text().strip()
        if wav_p.exists():
            self.current_ref_audio = wav_p
            self.current_ref_dur = dur
            self.input_ref_text.setPlainText(txt)
            self._update_reference_quality_indicator(wav_p)
            self.save_profile_and_bucket(silent=False)
            self.ft_log.appendPlainText(f"Сэмпл {wav_p.name} установлен как основной эталон профиля.")

    def _delete_selected_dataset_sample(self) -> None:
        row = self.dataset_table.currentRow()
        if row < 0:
            return
        self.audio_ctrl.stop()
        wav_p = self.dataset_table.item(row, 0).data(Qt.UserRole)
        self.dataset_table.removeRow(row)
        if wav_p:
            Path(wav_p).unlink(missing_ok=True)
        self._save_dataset_table_edits()

    def _save_dataset_table_edits(self) -> None:
        if not self.current_dataset_dir:
            return
        items: List[DatasetItem] = []
        total_dur = 0.0
        for r in range(self.dataset_table.rowCount()):
            w_name = self.dataset_table.item(r, 0).text()
            w_path = Path(self.dataset_table.item(r, 0).data(Qt.UserRole))
            dur = float(self.dataset_table.item(r, 1).text())
            txt = self.dataset_table.item(r, 2).text().strip()
            total_dur += dur
            items.append(DatasetItem(wav_name=w_name, wav_path=w_path, duration_sec=dur, transcript=txt))
        self.trainer.save_metadata(self.current_dataset_dir, items)
        self.lbl_dataset_summary.setText(f"Сэмплов: {len(items)} | Длительность: {total_dur:.1f} сек")

    def _start_finetuning(self) -> None:
        if not self.current_dataset_dir or not (self.current_dataset_dir / "metadata.csv").exists():
            QMessageBox.warning(self, "Внимание", "Сначала подготовьте датасет (Шаг 1).")
            return

        self._save_dataset_table_edits()

        if self._auto_fill_ref_from_dataset(self.current_dataset_dir) or not self.current_profile_id:
            prof = self.save_profile_and_bucket(silent=True)
            if not prof:
                QMessageBox.warning(self, "Внимание", "Не удалось автоматически создать профиль.")
                return

        self.audio_ctrl.stop()
        self.synthesizer.unload_all()

        self.btn_start_ft.setEnabled(False)
        self.btn_stop_ft.setEnabled(True)
        self.ft_progress.setValue(0)

        prof_name = self.input_profile_name.text().strip() or "Голос"
        task_key = f"ft_{int(time.time() * 1000)}"
        self._current_ft_task_key = task_key
        self.sys_task_started.emit(
            task_key,
            f"Fine-Tuning F5-TTS: «{prof_name}» ({self.spin_epochs.value()} эпох)",
            self.trainer.request_stop,
        )

        worker = FineTuneWorker(
            trainer=self.trainer,
            dataset_dir=self.current_dataset_dir,
            epochs=self.spin_epochs.value(),
            lr=self.spin_lr.value(),
        )
        self._last_ft_worker = worker
        self._active_workers.append(worker)

        def _on_ft_prog(c: int, t: int) -> None:
            self.ft_progress.setMaximum(max(1, t))
            self.ft_progress.setValue(c)
            pct = int((c / max(1, t)) * 100)
            self.sys_task_updated.emit(task_key, pct, f"Шаг обучения {c}/{t}")

        worker.log_msg.connect(self.ft_log.appendPlainText)
        worker.progress.connect(_on_ft_prog)
        worker.finished_ok.connect(self._on_ft_finished)
        worker.failed.connect(self._on_ft_failed)
        worker.finished.connect(
            lambda: self._active_workers.remove(worker) if worker in self._active_workers else None
        )
        worker.start()

    @Slot(str, str)
    def _on_ft_finished(self, ckpt_path: str, vocab_path: str) -> None:
        self.btn_start_ft.setEnabled(True)
        self.btn_stop_ft.setEnabled(False)
        task_key = getattr(self, "_current_ft_task_key", "")
        if task_key:
            self.sys_task_finished.emit(
                task_key, True, f"Веса сохранены: {Path(ckpt_path).name}", ""
            )

        if self.current_profile_id:
            self.db.update_profile_finetune(
                self.current_profile_id, ckpt_path, vocab_path, str(self.current_dataset_dir)
            )
            p = self.db.get_profile_by_id(self.current_profile_id)
            if p:
                self.refresh_profiles_list(select_name=p["name"], populate_editor=True)
        self.profiles_updated.emit()
        QMessageBox.information(
            self,
            "Обучение завершено",
            f"Дообученные веса и лучший эталон датасета успешно привязаны к профилю!\n{ckpt_path}",
        )

    @Slot(str)
    def _on_ft_failed(self, err: str) -> None:
        self.btn_start_ft.setEnabled(True)
        self.btn_stop_ft.setEnabled(False)
        full_log = getattr(self._last_ft_worker, "last_error_log", "") or err
        task_key = getattr(self, "_current_ft_task_key", "")
        if task_key:
            self.sys_task_finished.emit(task_key, False, err, full_log)
        self._show_error("Ошибка глубокого обучения (Fine-Tuning)", err, full_log)
