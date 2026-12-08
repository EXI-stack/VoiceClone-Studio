import logging
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import (
    DEFAULT_CFG_STRENGTH,
    DEFAULT_EMOTION_CATEGORIES,
    DEFAULT_SAMPLE_RATE,
    EQ_MATCHING_LABEL,
    EQ_MATCHING_TOOLTIP,
    EXPORT_CHANNELS,
    EXPORT_FORMATS,
    EXPORT_SAMPLE_RATES,
    OUTPUTS_DIR,
    PARAGRAPH_PAUSE_MS,
    SENTENCE_PAUSE_MS,
    SYNTHESIS_PRESETS,
)
from core.text_processor import LongTextProcessor, RussianAccentizer
from core.tts_engines import LongFormSynthesizer
from database import DatabaseManager
from ui.icons import app_icon
from ui.widgets.accent_text_editor import AccentTextEditor
from ui.widgets.collapsible_box import CollapsibleBox
from ui.widgets.modern_combobox import ModernComboBox
from ui.widgets.take_selector import TakeSelectorWidget
from ui.widgets.transport_bar import SafeAudioPlayerController
from workers.job_queue_worker import AsyncJobQueueWorker

try:
    from ui.dialogs.error_dialog import ErrorReportDialog, format_exception_report
except ImportError:
    ErrorReportDialog = None  # type: ignore

    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


logger = logging.getLogger(__name__)


def _safe_app_icon(name: str, fallback: str = "type", color: Optional[str] = None):
    try:
        icon = app_icon(name, color) if color is not None else app_icon(name)
        if icon is not None and not icon.isNull():
            return icon
    except Exception:
        pass
    try:
        return app_icon(fallback, color) if color is not None else app_icon(fallback)
    except Exception:
        return app_icon("type")


class AccentPreviewWorker(QThread):

    status_update = Signal(str)
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(
        self,
        raw_text: str,
        acc_key: str,
        rules: List[Dict[str, Any]],
        text_processor: LongTextProcessor,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.raw_text = raw_text
        self.acc_key = acc_key
        self.rules = rules
        self.text_processor = text_processor
        self.last_error_summary: str = ""
        self.last_error_log: str = ""

    def run(self) -> None:
        try:
            RussianAccentizer.set_active_engine_key(self.acc_key)
            acc_title = "Accentik" if self.acc_key == "accentik" else "RUAccent"

            if not RussianAccentizer.is_engine_loaded(self.acc_key):
                self.status_update.emit(
                    f"Первый запуск: загрузка нейросети {acc_title} в память..."
                )
                RussianAccentizer.load_engine(self.acc_key)

            lines = self.raw_text.splitlines()
            total_non_empty = max(1, sum(1 for l in lines if l.strip()))
            done_lines = 0
            processed_lines: List[str] = []

            for line in lines:
                s_line = line.strip()
                if not s_line:
                    processed_lines.append("")
                    continue
                done_lines += 1
                if total_non_empty > 3:
                    self.status_update.emit(
                        f"Расстановка ударений ({acc_title}): строка {done_lines}/{total_non_empty}..."
                    )
                else:
                    self.status_update.emit(f"Расстановка ударений ({acc_title})...")

                role_m = LongTextProcessor.ROLE_LINE_REGEX.match(s_line)
                if role_m:
                    prefix = s_line[: role_m.start(3)]
                    body = role_m.group(3)
                    body_clean = LongTextProcessor.clean_text(
                        body, normalize_numbers=True, lexicon_rules=self.rules
                    )
                    body_acc = self.text_processor.accentizer.process(body_clean, force=True)
                    processed_lines.append(f"{prefix}{body_acc}")
                else:
                    line_clean = LongTextProcessor.clean_text(
                        s_line, normalize_numbers=True, lexicon_rules=self.rules
                    )
                    line_acc = self.text_processor.accentizer.process(line_clean, force=True)
                    processed_lines.append(line_acc)

            self.finished_ok.emit("\n".join(processed_lines), acc_title)
        except Exception as exc:
            summary, full_log = format_exception_report(
                f"Автоматическая расстановка ударений ({self.acc_key})", exc
            )
            self.last_error_summary = summary
            self.last_error_log = full_log
            self.failed.emit(summary)


class StudioTTSView(QWidget):

    create_voice_requested = Signal()
    open_lexicon_requested = Signal()

    def __init__(
        self,
        db: DatabaseManager,
        synthesizer: LongFormSynthesizer,
        queue_worker: AsyncJobQueueWorker,
        audio_ctrl: SafeAudioPlayerController,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.db = db
        self.synthesizer = synthesizer
        self.queue_worker = queue_worker
        self.audio_ctrl = audio_ctrl

        self.current_history_id: Optional[int] = None
        self.role_combos: Dict[str, ModernComboBox] = {}
        self.preset_buttons: Dict[str, QPushButton] = {}
        self._accent_worker: Optional[AccentPreviewWorker] = None
        self._last_stats_error: bool = False
        self._cancel_pending: bool = False

        self.stats_timer = QTimer(self)
        self.stats_timer.setSingleShot(True)
        self.stats_timer.setInterval(250)
        self.stats_timer.timeout.connect(self._compute_text_stats)

        self._build_ui()
        self.refresh_profiles_and_emotions()
        self.refresh_history_table()
        self.sync_cancel_button_state()

        self.shortcut_gen = QShortcut(QKeySequence("Ctrl+Return"), self)
        self.shortcut_gen.activated.connect(self._enqueue_synthesis_job)

        self.shortcut_edit_accents = QShortcut(QKeySequence("Ctrl+E"), self)
        self.shortcut_edit_accents.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.shortcut_edit_accents.activated.connect(self._enter_edit_mode_shortcut)

        self.shortcut_save_accent_view = QShortcut(QKeySequence("Ctrl+S"), self)
        self.shortcut_save_accent_view.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.shortcut_save_accent_view.activated.connect(self._enter_preview_mode_shortcut)

    def _show_error(self, title: str, summary: str, full_log: str = "") -> None:
        if ErrorReportDialog is not None:
            dlg = ErrorReportDialog(title, summary, full_log or summary, self)
            dlg.exec()
        else:
            QMessageBox.critical(self, title, summary)

    def _set_status(self, text: str, warning: bool = False) -> None:
        if warning:
            self.lbl_tts_status.setStyleSheet("color: #f59e0b; font-weight: 600;")
        else:
            self.lbl_tts_status.setStyleSheet("color: #94a3b8;")
        self.lbl_tts_status.setText(text)

    def _has_active_synthesis_jobs(self) -> bool:
        try:
            jobs = self.db.get_queue_jobs(limit=30)
            return any(j.get("status") in ("running", "pending") for j in jobs)
        except Exception:
            return bool(self.queue_worker.isRunning())

    def sync_cancel_button_state(self) -> None:
        has_active = self._has_active_synthesis_jobs()
        if not has_active:
            self._cancel_pending = False
        self.btn_cancel_gen.setEnabled(has_active and not self._cancel_pending)

    def _cancel_current_synthesis(self) -> None:
        self._cancel_pending = True
        self.btn_cancel_gen.setEnabled(False)
        self._set_status("Остановка текущей генерации...", warning=True)
        self.queue_worker.cancel_current_job()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        voice_card = QFrame()
        voice_card.setObjectName("cardFrame")
        vc_layout = QHBoxLayout(voice_card)
        vc_layout.setContentsMargins(12, 8, 12, 8)
        vc_layout.setSpacing(10)

        lbl_v = QLabel("Голос:")
        lbl_v.setStyleSheet("font-weight: 700; color: #93c5fd; border: none;")
        vc_layout.addWidget(lbl_v)

        self.tts_profile_combo = ModernComboBox()
        self.tts_profile_combo.setMinimumWidth(230)
        self.tts_profile_combo.setToolTip("Выберите голос, которым нужно озвучить текст.")
        self.tts_profile_combo.currentIndexChanged.connect(self._on_profile_combo_changed)
        vc_layout.addWidget(self.tts_profile_combo, 2)

        self.btn_quick_new_voice = QPushButton(app_icon("plus"), "Новый голос")
        self.btn_quick_new_voice.setToolTip("Перейти к быстрому созданию нового голоса с микрофона или из файла.")
        self.btn_quick_new_voice.clicked.connect(self.create_voice_requested.emit)
        vc_layout.addWidget(self.btn_quick_new_voice)

        lbl_emo = QLabel("Интонация:")
        lbl_emo.setStyleSheet("border: none; color: #cbd5e1;")
        vc_layout.addWidget(lbl_emo)

        self.tts_emotion_combo = ModernComboBox()
        self.tts_emotion_combo.setToolTip("Выберите эмоциональный оттенок голоса (по умолчанию Neutral).")
        vc_layout.addWidget(self.tts_emotion_combo, 1)

        vc_layout.addSpacing(12)

        self.btn_mode_single = QPushButton(app_icon("mic"), "Обычный текст")
        self.btn_mode_single.setObjectName("modeBtn")
        self.btn_mode_single.setProperty("active", "true")
        self.btn_mode_single.setToolTip("Весь введённый текст читает один выбранный голос.")
        self.btn_mode_single.clicked.connect(lambda: self._set_reading_mode(False))
        vc_layout.addWidget(self.btn_mode_single)

        self.btn_mode_multi = QPushButton(app_icon("masks"), "По ролям ([Имя]: реплика)")
        self.btn_mode_multi.setObjectName("modeBtn")
        self.btn_mode_multi.setProperty("active", "false")
        self.btn_mode_multi.setToolTip("Режим многоголосого диалога: каждому персонажу в [скобках] назначается свой голос.")
        self.btn_mode_multi.clicked.connect(lambda: self._set_reading_mode(True))
        vc_layout.addWidget(self.btn_mode_multi)

        self.combo_method = ModernComboBox()
        self.combo_method.addItem(app_icon("mic"), "Одноголосый (Книга / Монолог)", False)
        self.combo_method.addItem(app_icon("masks"), "Многоголосый по ролям ([Персонаж]: реплика)", True)
        self.combo_method.setVisible(False)
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        vc_layout.addWidget(self.combo_method)

        layout.addWidget(voice_card)

        text_toolbar = QHBoxLayout()
        self.lbl_text_stats = QLabel("Слов: 0 | Символов: 0 | Ожидаемая длительность: ~0.0 мин")
        self.lbl_text_stats.setStyleSheet("color: #a78bfa; font-weight: 600;")
        text_toolbar.addWidget(self.lbl_text_stats)

        text_toolbar.addStretch()

        self.btn_preview_accents = QPushButton(app_icon("type"), "Расставить ударения")
        self.btn_preview_accents.setToolTip(
            "Прогнать текущий текст через активную нейросеть ударений (Accentik / RUAccent) и Словарь лора.\n"
            "После расстановки ударения отобразятся КАПСОМ с подсветкой, а формат с '+' сохранится для озвучки."
        )
        self.btn_preview_accents.clicked.connect(self._preview_accents_in_editor)
        text_toolbar.addWidget(self.btn_preview_accents)

        self.btn_toggle_accent_view = QPushButton(_safe_app_icon("edit", "type"), "Редактировать (+)")
        self.btn_toggle_accent_view.setObjectName("accentToggleBtn")
        self.btn_toggle_accent_view.setProperty("editing", "false")
        self.btn_toggle_accent_view.setEnabled(False)
        self.btn_toggle_accent_view.setToolTip(
            "Сначала расставьте ударения или добавьте '+' вручную, чтобы переключаться\n"
            "между просмотром КАПСОМ и редактированием знаков '+' (Ctrl+E / Ctrl+S)."
        )
        self.btn_toggle_accent_view.clicked.connect(self._on_toggle_accent_view_clicked)
        text_toolbar.addWidget(self.btn_toggle_accent_view)

        self.btn_insert_accent = QPushButton(app_icon("plus"), "Ударение (+)")
        self.btn_insert_accent.setToolTip(
            "Поставьте курсор ПЕРЕД ударной гласной (например: з|амок) и нажмите эту кнопку,\n"
            "чтобы принудительно задать правильное ударение (з+амок)."
        )
        self.btn_insert_accent.clicked.connect(self._insert_accent_plus)
        text_toolbar.addWidget(self.btn_insert_accent)

        self.btn_open_lexicon = QPushButton(app_icon("book"), "Словарь ударений")
        self.btn_open_lexicon.setToolTip("Открыть словарь ударений и сложных слов прямо поверх этого окна.")
        self.btn_open_lexicon.clicked.connect(self.open_lexicon_requested.emit)
        text_toolbar.addWidget(self.btn_open_lexicon)

        self.btn_load_txt = QPushButton(app_icon("folder_open"), "Открыть .TXT / .MD")
        self.btn_load_txt.setToolTip("Загрузить готовый текст или книгу из файла на диске.")
        self.btn_load_txt.clicked.connect(self._load_text_file)
        text_toolbar.addWidget(self.btn_load_txt)

        layout.addLayout(text_toolbar)

        mid_splitter = QSplitter(Qt.Horizontal)

        text_container = QWidget()
        tc_layout = QVBoxLayout(text_container)
        tc_layout.setContentsMargins(0, 0, 0, 0)

        self.tts_text_edit = AccentTextEditor()
        self.tts_text_edit.setObjectName("ttsTextEdit")
        self.tts_text_edit.setPlaceholderText(
            "Введите или вставьте текст для озвучивания...\n\n"
            "Советы:\n"
            "• Нажмите большую кнопку «ОЗВУЧИТЬ ТЕКСТ» (или Ctrl+Enter), чтобы сразу услышать результат.\n"
            "• Ударения и буква 'ё' ставятся автоматически нейросетью Accentik / RUAccent (выбирается в разделе «Модели и память»).\n"
            "• Нажмите «Расставить ударения», чтобы просмотреть ударения КАПСОМ с подсветкой. Для правок нажмите «Редактировать (+)» или дважды кликните по слову.\n"
            "• Если нужен диалог несколькими голосами — переключитесь выше в режим «По ролям»."
        )
        self.tts_text_edit.raw_text_changed.connect(self._on_text_changed)
        self.tts_text_edit.preview_mode_changed.connect(self._on_editor_preview_mode_changed)
        self.tts_text_edit.accents_availability_changed.connect(self._on_accents_availability_changed)
        tc_layout.addWidget(self.tts_text_edit, 1)
        mid_splitter.addWidget(text_container)

        self.roles_box = QGroupBox("Персонажи и голоса в диалоге")
        roles_layout = QVBoxLayout(self.roles_box)
        r_btn_row = QHBoxLayout()
        self.btn_scan_roles = QPushButton(app_icon("refresh"), "Найти роли")
        self.btn_scan_roles.clicked.connect(self._scan_speakers_in_text)
        self.btn_insert_role_tag = QPushButton(app_icon("plus"), "Вставить [Роль]:")
        self.btn_insert_role_tag.clicked.connect(self._insert_sample_role_line)
        r_btn_row.addWidget(self.btn_scan_roles)
        r_btn_row.addWidget(self.btn_insert_role_tag)
        roles_layout.addLayout(r_btn_row)

        self.roles_table = QTableWidget(0, 2)
        self.roles_table.setHorizontalHeaderLabels(["Персонаж в [скобках]", "Голосовой профиль"])
        self.roles_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.roles_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        roles_layout.addWidget(self.roles_table, 1)
        self.roles_box.setVisible(False)
        mid_splitter.addWidget(self.roles_box)

        mid_splitter.setStretchFactor(0, 3)
        mid_splitter.setStretchFactor(1, 1)
        layout.addWidget(mid_splitter, 3)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)

        act_row.addWidget(QLabel("Стиль подачи:"))
        for preset_name, preset_cfg in SYNTHESIS_PRESETS.items():
            btn_p = QPushButton(preset_name)
            btn_p.setObjectName("modeBtn")
            btn_p.setToolTip(preset_cfg["description"])
            btn_p.clicked.connect(lambda checked=False, p_name=preset_name: self._apply_preset(p_name))
            act_row.addWidget(btn_p)
            self.preset_buttons[preset_name] = btn_p

        act_row.addStretch()

        self.btn_generate = QPushButton(app_icon("rocket", "#ffffff"), "ОЗВУЧИТЬ ТЕКСТ (Ctrl+Enter)")
        self.btn_generate.setObjectName("successBtn")
        self.btn_generate.setMinimumHeight(44)
        self.btn_generate.setMinimumWidth(290)
        self.btn_generate.setToolTip(
            "Запустить озвучку текста выбранным голосом.\n"
            "Готовая запись сразу загрузится в нижний плеер!"
        )
        self.btn_generate.clicked.connect(self._enqueue_synthesis_job)

        self.btn_cancel_gen = QPushButton(app_icon("stop", "#f1949b"), "Стоп")
        self.btn_cancel_gen.setObjectName("dangerBtn")
        self.btn_cancel_gen.setMinimumHeight(44)
        self.btn_cancel_gen.setEnabled(False)
        self.btn_cancel_gen.setToolTip("Остановить текущую генерацию.")
        self.btn_cancel_gen.clicked.connect(self._cancel_current_synthesis)

        act_row.addWidget(self.btn_generate)
        act_row.addWidget(self.btn_cancel_gen)
        layout.addLayout(act_row)

        prog_row = QHBoxLayout()
        self.tts_progress = QProgressBar()
        self.tts_progress.setMaximumWidth(280)
        prog_row.addWidget(self.tts_progress)
        self.lbl_editor_mode_badge = QLabel("")
        self.lbl_editor_mode_badge.setObjectName("editorModeBadge")
        self.lbl_editor_mode_badge.setProperty("editing", "false")
        self.lbl_editor_mode_badge.setVisible(False)
        prog_row.addWidget(self.lbl_editor_mode_badge)
        self.lbl_tts_status = QLabel("Готов к озвучке.")
        self.lbl_tts_status.setStyleSheet("color: #94a3b8;")
        prog_row.addWidget(self.lbl_tts_status, 1)
        layout.addLayout(prog_row)

        self.take_selector = TakeSelectorWidget(self)
        self.take_selector.play_take_requested.connect(
            lambda path_s: self.audio_ctrl.toggle_play(Path(path_s), title_label=Path(path_s).name)
        )
        self.take_selector.favorite_take_selected.connect(self._on_favorite_take_selected)
        layout.addWidget(self.take_selector)

        self.adv_box = CollapsibleBox(
            "Тонкие настройки (Движок ИИ, Скорость речи, Количество дублей, Паузы и Формат файла)",
            expanded=False,
        )
        self._populate_advanced_settings(self.adv_box.content_layout)
        layout.addWidget(self.adv_box)

        hist_box = QGroupBox("Последние озвучки (кликните по строке для мгновенного прослушивания)")
        hist_layout = QVBoxLayout(hist_box)
        hist_layout.setContentsMargins(8, 8, 8, 6)
        hist_layout.setSpacing(4)

        self.history_table = QTableWidget(0, 5)
        self.history_table.setHorizontalHeaderLabels(["Время", "Голос", "Длит.", "Дубли", "Файл"])
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.history_table.setMaximumHeight(105)
        self.history_table.itemClicked.connect(self._on_history_row_clicked)
        hist_layout.addWidget(self.history_table)

        h_btns = QHBoxLayout()
        self.btn_play_hist = QPushButton(app_icon("play"), "Прослушать")
        self.btn_play_hist.clicked.connect(self._play_selected_history_item)
        self.btn_clear_hist = QPushButton(app_icon("trash"), "Очистить историю")
        self.btn_clear_hist.clicked.connect(self._clear_history)
        h_btns.addWidget(self.btn_play_hist)
        h_btns.addWidget(self.btn_clear_hist)
        h_btns.addStretch()
        hist_layout.addLayout(h_btns)
        layout.addWidget(hist_box)

    def _populate_advanced_settings(self, target_layout: QVBoxLayout) -> None:
        row0 = QHBoxLayout()
        row0.addWidget(QLabel("Движок синтеза:"))
        self.tts_engine_combo = ModernComboBox()
        self.tts_engine_combo.setToolTip(
            "• F5-TTS Russian — студийное клонирование голоса (рекомендуется).\n"
            "• Silero TTS v5 RU — сверхбыстрый синтез (работает даже без видеокарты).\n"
            "• XTTS-v2 — мультиязычная модель Coqui TTS.\n"
            "• Системный Offline TTS — тестовый режим."
        )
        for eng_name in self.synthesizer.engines.keys():
            self.tts_engine_combo.addItem(eng_name)
        row0.addWidget(self.tts_engine_combo, 1)

        row0.addWidget(QLabel("Вариантов (дублей за раз):"))
        self.spin_takes = QSpinBox()
        self.spin_takes.setRange(1, 5)
        self.spin_takes.setValue(1)
        self.spin_takes.setToolTip(
            "Если поставить 2–5, нейросеть создаст сразу несколько вариантов с разной живой интонацией,\n"
            "чтобы вы могли выбрать лучший дубль."
        )
        row0.addWidget(self.spin_takes)

        self.chk_accents = QCheckBox("Авто-ударения (Accentik / RUAccent + Словарь)")
        self.chk_accents.setChecked(True)
        row0.addWidget(self.chk_accents)

        self.chk_use_finetuned = QCheckBox("Использовать Fine-Tuned веса (если есть)")
        self.chk_use_finetuned.setChecked(True)
        row0.addWidget(self.chk_use_finetuned)
        target_layout.addLayout(row0)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Скорость речи:"))
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.6, 1.5)
        self.spin_speed.setSingleStep(0.05)
        self.spin_speed.setValue(1.0)
        row1.addWidget(self.spin_speed)

        row1.addWidget(QLabel("Качество (NFE):"))
        self.spin_nfe = QSpinBox()
        self.spin_nfe.setRange(16, 64)
        self.spin_nfe.setSingleStep(8)
        self.spin_nfe.setValue(32)
        row1.addWidget(self.spin_nfe)

        row1.addWidget(QLabel("Сила эталона (CFG):"))
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setRange(1.0, 4.0)
        self.spin_cfg.setSingleStep(0.2)
        self.spin_cfg.setValue(DEFAULT_CFG_STRENGTH)
        row1.addWidget(self.spin_cfg)

        row1.addWidget(QLabel("Пауза предлож. (мс):"))
        self.spin_sent_pause = QSpinBox()
        self.spin_sent_pause.setRange(50, 1500)
        self.spin_sent_pause.setSingleStep(50)
        self.spin_sent_pause.setValue(SENTENCE_PAUSE_MS)
        row1.addWidget(self.spin_sent_pause)

        row1.addWidget(QLabel("Пауза абзаца (мс):"))
        self.spin_para_pause = QSpinBox()
        self.spin_para_pause.setRange(200, 3000)
        self.spin_para_pause.setSingleStep(50)
        self.spin_para_pause.setValue(PARAGRAPH_PAUSE_MS)
        row1.addWidget(self.spin_para_pause)

        btn_reset = QPushButton(app_icon("refresh"), "Сброс")
        btn_reset.clicked.connect(self._reset_params)
        row1.addWidget(btn_reset)
        target_layout.addLayout(row1)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Формат:"))
        self.combo_export_fmt = ModernComboBox()
        for fmt in EXPORT_FORMATS:
            self.combo_export_fmt.addItem(fmt.upper(), fmt)
        row3.addWidget(self.combo_export_fmt)

        row3.addWidget(QLabel("Частота:"))
        self.combo_export_sr = ModernComboBox()
        for sr in EXPORT_SAMPLE_RATES:
            self.combo_export_sr.addItem(f"{sr} Hz", sr)
        self.combo_export_sr.setCurrentIndex(1)
        row3.addWidget(self.combo_export_sr)

        row3.addWidget(QLabel("Каналы:"))
        self.combo_export_ch = ModernComboBox()
        for label_ch, ch_num in EXPORT_CHANNELS.items():
            self.combo_export_ch.addItem(label_ch, ch_num)
        row3.addWidget(self.combo_export_ch)
        row3.addStretch()
        target_layout.addLayout(row3)

        row4 = QHBoxLayout()
        self.chk_eq_match = QCheckBox(EQ_MATCHING_LABEL)
        self.chk_eq_match.setChecked(False)
        self.chk_eq_match.setToolTip(EQ_MATCHING_TOOLTIP)
        row4.addWidget(self.chk_eq_match)

        self.input_eq_ref_file = QLineEdit()
        self.input_eq_ref_file.setPlaceholderText("Образец файла из игры для подгонки АЧХ (опционально)...")
        row4.addWidget(self.input_eq_ref_file, 1)

        btn_pick_eq = QPushButton(app_icon("folder_open"), "")
        btn_pick_eq.setToolTip("Выбрать файл-образец для EQ-подгонки")
        btn_pick_eq.setFixedWidth(44)
        btn_pick_eq.clicked.connect(self._pick_eq_ref_file)
        row4.addWidget(btn_pick_eq)
        target_layout.addLayout(row4)

    def _set_reading_mode(self, multi_role: bool) -> None:
        self.combo_method.setCurrentIndex(1 if multi_role else 0)
        self.btn_mode_single.setProperty("active", "false" if multi_role else "true")
        self.btn_mode_multi.setProperty("active", "true" if multi_role else "false")
        for b in (self.btn_mode_single, self.btn_mode_multi):
            b.style().unpolish(b)
            b.style().polish(b)

    def _sync_accent_mode_controls(self) -> None:
        in_preview = self.tts_text_edit.is_preview_mode()
        has_acc = self.tts_text_edit.has_accents()

        self.btn_insert_accent.setEnabled(not in_preview)
        if in_preview:
            self.btn_insert_accent.setToolTip(
                "Редактор находится в режиме просмотра ударений (КАПС).\n"
                "Нажмите «Редактировать (+)» или дважды кликните по тексту, чтобы вручную менять ударения."
            )
        else:
            self.btn_insert_accent.setToolTip(
                "Поставьте курсор ПЕРЕД ударной гласной (например: з|амок) и нажмите эту кнопку,\n"
                "чтобы принудительно задать правильное ударение (з+амок)."
            )

        if in_preview:
            self.btn_toggle_accent_view.setEnabled(True)
            self.btn_toggle_accent_view.setIcon(_safe_app_icon("edit", "type"))
            self.btn_toggle_accent_view.setText("Редактировать (+)")
            self.btn_toggle_accent_view.setProperty("editing", "false")
            self.btn_toggle_accent_view.setToolTip(
                "Вернуть текст с плюсиками (+) для редактирования слов и ударений (Ctrl+E или двойной клик по тексту)."
            )
            self.lbl_editor_mode_badge.setText("Просмотр ударений (КАПС)")
            self.lbl_editor_mode_badge.setProperty("editing", "false")
            self.lbl_editor_mode_badge.setVisible(True)
        elif has_acc:
            self.btn_toggle_accent_view.setEnabled(True)
            self.btn_toggle_accent_view.setIcon(_safe_app_icon("eye", "type"))
            self.btn_toggle_accent_view.setText("Сохранить вид (КАПС)")
            self.btn_toggle_accent_view.setProperty("editing", "true")
            self.btn_toggle_accent_view.setToolTip(
                "Сохранить правки и вернуть удобный визуальный просмотр ударений КАПСОМ (Ctrl+S)."
            )
            self.lbl_editor_mode_badge.setText("Редактирование (+)")
            self.lbl_editor_mode_badge.setProperty("editing", "true")
            self.lbl_editor_mode_badge.setVisible(True)
        else:
            self.btn_toggle_accent_view.setEnabled(False)
            self.btn_toggle_accent_view.setIcon(_safe_app_icon("edit", "type"))
            self.btn_toggle_accent_view.setText("Редактировать (+)")
            self.btn_toggle_accent_view.setProperty("editing", "false")
            self.btn_toggle_accent_view.setToolTip(
                "Сначала расставьте ударения или добавьте '+' вручную, чтобы переключаться\n"
                "между просмотром КАПСОМ и редактированием знаков '+' (Ctrl+E / Ctrl+S)."
            )
            self.lbl_editor_mode_badge.setVisible(False)

        for w in (self.btn_toggle_accent_view, self.lbl_editor_mode_badge):
            w.style().unpolish(w)
            w.style().polish(w)

    def _on_editor_preview_mode_changed(self, in_preview: bool) -> None:
        self._sync_accent_mode_controls()
        if in_preview:
            self._set_status("Правки сохранены. Активен визуальный просмотр ударений (КАПС).")
        elif self.tts_text_edit.has_accents():
            self._set_status(
                "Режим редактирования (+): правьте текст и ударения, затем нажмите «Сохранить вид (КАПС)» (Ctrl+S)."
            )

    def _on_accents_availability_changed(self, _has_acc: bool) -> None:
        self._sync_accent_mode_controls()

    def _on_toggle_accent_view_clicked(self) -> None:
        self.tts_text_edit.toggle_preview_mode()

    def _enter_edit_mode_shortcut(self) -> None:
        if self.tts_text_edit.is_preview_mode():
            self.tts_text_edit.set_preview_mode(False)
            self.tts_text_edit.setFocus()

    def _enter_preview_mode_shortcut(self) -> None:
        if not self.tts_text_edit.is_preview_mode() and self.tts_text_edit.has_accents():
            self.tts_text_edit.set_preview_mode(True)

    def _insert_accent_plus(self) -> None:
        self.tts_text_edit.insert_accent_plus()

    def _preview_accents_in_editor(self) -> None:
        if self._accent_worker is not None and self._accent_worker.isRunning():
            return

        raw = self.tts_text_edit.get_raw_text().strip()
        if not raw:
            return

        acc_key = self.db.get_setting("accent_model", "accentik")
        rules = self.db.get_pronunciation_rules(only_enabled=True)

        self.btn_preview_accents.setEnabled(False)
        self.btn_preview_accents.setText("Расстановка...")
        self.btn_toggle_accent_view.setEnabled(False)

        self._accent_worker = AccentPreviewWorker(
            raw_text=raw,
            acc_key=acc_key,
            rules=rules,
            text_processor=self.synthesizer.text_processor,
            parent=self,
        )
        self._accent_worker.status_update.connect(lambda msg: self._set_status(msg, warning=False))
        self._accent_worker.finished_ok.connect(self._on_accent_preview_done)
        self._accent_worker.failed.connect(self._on_accent_preview_failed)
        self._accent_worker.start()

    def _on_accent_preview_done(self, accented_text: str, acc_title: str) -> None:
        self.btn_preview_accents.setEnabled(True)
        self.btn_preview_accents.setText("Расставить ударения")

        display_mode = self.db.get_setting("accent_display_mode", "caps_color")
        auto_preview = (display_mode != "raw_plus")
        self.tts_text_edit.apply_accented_text(accented_text, enter_preview=auto_preview)
        self._sync_accent_mode_controls()

        if self.tts_text_edit.is_preview_mode():
            self._set_status(
                f"Ударения и буква 'ё' расставлены ({acc_title}). "
                "Включён просмотр КАПСОМ — нажмите «Редактировать (+)» или дважды кликните по тексту для правок."
            )
        else:
            self._set_status(f"Ударения (+) и буква 'ё' расставлены ({acc_title}).")

    def _on_accent_preview_failed(self, err_msg: str) -> None:
        self.btn_preview_accents.setEnabled(True)
        self.btn_preview_accents.setText("Расставить ударения")
        self._sync_accent_mode_controls()
        first_line = err_msg.splitlines()[0] if err_msg else "Неизвестная ошибка"
        self._set_status(f"Ошибка расстановки ударений: {first_line}", warning=True)
        full_log = getattr(self._accent_worker, "last_error_log", "") or err_msg
        self._show_error("Ошибка расстановки ударений", err_msg, full_log)

    def refresh_profiles_and_emotions(self) -> None:
        profiles = self.db.get_profiles()
        cur_id = self.tts_profile_combo.currentData()["id"] if self.tts_profile_combo.currentData() else None
        self.tts_profile_combo.blockSignals(True)
        self.tts_profile_combo.clear()
        sel_idx = 0
        for idx, p in enumerate(profiles):
            badge = " ★ [Fine-Tuned]" if p.get("finetuned_ckpt_path") else ""
            self.tts_profile_combo.addItem(app_icon("mic"), f"{p['name']}{badge}", p)
            if cur_id and p["id"] == cur_id:
                sel_idx = idx
        self.tts_profile_combo.blockSignals(False)
        if profiles:
            self.tts_profile_combo.setCurrentIndex(sel_idx)
            self._on_profile_combo_changed()
        self._scan_speakers_in_text()

    def _on_profile_combo_changed(self) -> None:
        p = self.tts_profile_combo.currentData()
        self.tts_emotion_combo.clear()
        if not p:
            for c in DEFAULT_EMOTION_CATEGORIES:
                self.tts_emotion_combo.addItem(c)
            return
        buckets = p.get("emotion_buckets", [])
        added = set()
        for b in buckets:
            c_name = b["category_name"]
            self.tts_emotion_combo.addItem(c_name, c_name)
            added.add(c_name)
        for c in DEFAULT_EMOTION_CATEGORIES:
            if c not in added:
                self.tts_emotion_combo.addItem(c, c)

    def _on_method_changed(self) -> None:
        is_multi = bool(self.combo_method.currentData())
        self.roles_box.setVisible(is_multi)
        if is_multi:
            self._scan_speakers_in_text()
        self.stats_timer.start()

    def _on_text_changed(self) -> None:
        self.stats_timer.start()

    def _compute_text_stats(self) -> None:
        text = self.tts_text_edit.get_raw_text()
        word_count = LongTextProcessor.count_words(text)
        is_multi = bool(self.combo_method.currentData())
        est_min = LongTextProcessor.estimate_speech_duration_minutes(text)

        try:
            chunks = self.synthesizer.text_processor.split_into_chunks(
                text, apply_accents=False, multi_speaker_mode=is_multi
            )
        except Exception as exc:
            logger.exception("Ошибка разбиения текста на фрагменты в _compute_text_stats")
            summary, _full_log = format_exception_report(
                "Разбиение текста на фрагменты (подсчёт статистики)", exc
            )
            first_line = summary.splitlines()[0] if summary else f"{exc.__class__.__name__}: {exc}"
            self._last_stats_error = True
            self.lbl_text_stats.setStyleSheet("color: #f59e0b; font-weight: 700;")
            self.lbl_text_stats.setText(
                f"Слов: {word_count:,} | Символов: {len(text):,} | "
                f"Ошибка разбора текста | Длительность: ~{est_min} мин".replace(",", " ")
            )
            self.lbl_text_stats.setToolTip(
                f"Не удалось разбить текст на фрагменты:\n{summary}\n\n"
                "Подробный Traceback записан в лог ошибок (voiceclone_errors.log)."
            )
            self._set_status(
                f"Предупреждение: ошибка сегментации текста ({first_line}). "
                "Проверьте текст перед запуском озвучки (Traceback записан в лог).",
                warning=True,
            )
            if is_multi:
                self._scan_speakers_in_text()
            return

        if self._last_stats_error:
            self._last_stats_error = False
            self.lbl_text_stats.setStyleSheet("color: #a78bfa; font-weight: 600;")
            self.lbl_text_stats.setToolTip("")
            self._set_status("Готов к озвучке.", warning=False)

        self.lbl_text_stats.setText(
            f"Слов: {word_count:,} | Символов: {len(text):,} | Фрагментов: {len(chunks)} | "
            f"Длительность: ~{est_min} мин".replace(",", " ")
        )
        if is_multi:
            self._scan_speakers_in_text()

    def _scan_speakers_in_text(self) -> None:
        speakers = LongTextProcessor.extract_speakers_from_script(self.tts_text_edit.get_raw_text())
        profiles = self.db.get_profiles()
        prev_selections = {
            sp: combo.currentData()
            for sp, combo in self.role_combos.items()
            if combo.currentData() is not None
        }
        self.role_combos.clear()
        self.roles_table.setRowCount(len(speakers))

        for row, sp_name in enumerate(speakers):
            sp_item = QTableWidgetItem(f"[{sp_name}]")
            sp_item.setFlags(sp_item.flags() & ~Qt.ItemIsEditable)
            self.roles_table.setItem(row, 0, sp_item)

            combo = ModernComboBox()
            sel_i = 0
            for idx, p in enumerate(profiles):
                combo.addItem(p["name"], int(p["id"]))
                if sp_name in prev_selections and int(p["id"]) == int(prev_selections[sp_name]):
                    sel_i = idx
                elif sp_name.lower() in p["name"].lower() or p["name"].lower() in sp_name.lower():
                    sel_i = idx
            if profiles:
                combo.setCurrentIndex(sel_i)
            self.role_combos[sp_name] = combo
            self.roles_table.setCellWidget(row, 1, combo)

    def _insert_sample_role_line(self) -> None:
        if self.tts_text_edit.is_preview_mode():
            self.tts_text_edit.set_preview_mode(False)
        p = self.tts_profile_combo.currentData()
        name = p["name"] if p else "Персонаж"
        emo = self.tts_emotion_combo.currentData() or "По умолчанию (Neutral)"
        cursor = self.tts_text_edit.textCursor()
        cursor.insertText(f"\n[{name} | {emo}]: Введите текст реплики...\n")
        self.tts_text_edit.setFocus()

    def _apply_preset(self, preset_name: str) -> None:
        cfg = SYNTHESIS_PRESETS.get(preset_name)
        if not cfg:
            return
        self.spin_speed.setValue(float(cfg["speed"]))
        self.spin_nfe.setValue(int(cfg["nfe_step"]))
        self.spin_cfg.setValue(float(cfg["cfg_strength"]))
        self.spin_sent_pause.setValue(int(cfg["sentence_pause_ms"]))
        self.spin_para_pause.setValue(int(cfg["paragraph_pause_ms"]))

        for name, btn in self.preset_buttons.items():
            btn.setProperty("active", "true" if name == preset_name else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        self._set_status(f"Выбран стиль подачи: {preset_name}")

    def _reset_params(self) -> None:
        self.spin_speed.setValue(1.0)
        self.spin_nfe.setValue(32)
        self.spin_cfg.setValue(DEFAULT_CFG_STRENGTH)
        self.spin_sent_pause.setValue(SENTENCE_PAUSE_MS)
        self.spin_para_pause.setValue(PARAGRAPH_PAUSE_MS)
        self.chk_accents.setChecked(True)
        self.chk_use_finetuned.setChecked(True)
        self.chk_eq_match.setChecked(False)
        for btn in self.preset_buttons.values():
            btn.setProperty("active", "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _pick_eq_ref_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите оригинальный аудиофайл игры для снятия АЧХ",
            "",
            "Audio Files (*.wav *.ogg *.flac *.mp3)",
        )
        if f:
            self.input_eq_ref_file.setText(f)
            self.chk_eq_match.setChecked(True)

    def _load_text_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Открыть текстовый файл", "", "Text Files (*.txt *.md)")
        if file_path:
            try:
                loaded_text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
                self.tts_text_edit.set_raw_text(loaded_text, preview_mode=False)
            except Exception as exc:
                summary, full_log = format_exception_report("Чтение текстового файла", exc)
                self._show_error("Ошибка чтения файла", summary, full_log)

    def _enqueue_synthesis_job(self) -> None:
        profile = self.tts_profile_combo.currentData()
        if not profile:
            ans = QMessageBox.question(
                self,
                "Нет сохранённого голоса",
                "У вас ещё не создан голосовой профиль.\nПерейти к созданию голоса прямо сейчас?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans == QMessageBox.Yes:
                self.create_voice_requested.emit()
            return

        text = self.tts_text_edit.get_raw_text().strip()
        if not text:
            QMessageBox.warning(self, "Пустой текст", "Введите или вставьте текст для озвучивания.")
            self.tts_text_edit.setFocus()
            return

        fmt = self.combo_export_fmt.currentData() or "wav"
        out_path = OUTPUTS_DIR / f"tts_{int(time.time() * 1000)}.{fmt}"
        is_multi = bool(self.combo_method.currentData())
        speaker_map_ids = {
            sp: int(combo.currentData())
            for sp, combo in self.role_combos.items()
            if combo.currentData() is not None
        }

        payload: Dict[str, Any] = {
            "profile_id": int(profile["id"]),
            "engine_name": self.tts_engine_combo.currentText(),
            "text": text,
            "output_path": str(out_path),
            "speed": self.spin_speed.value(),
            "nfe_step": self.spin_nfe.value(),
            "cfg_strength": self.spin_cfg.value(),
            "sentence_pause_ms": self.spin_sent_pause.value(),
            "paragraph_pause_ms": self.spin_para_pause.value(),
            "apply_accents": self.chk_accents.isChecked(),
            "use_finetuned": self.chk_use_finetuned.isChecked(),
            "emotion_category": self.tts_emotion_combo.currentData() or DEFAULT_EMOTION_CATEGORIES[0],
            "multi_speaker_mode": is_multi,
            "speaker_map_ids": speaker_map_ids,
            "takes_count": self.spin_takes.value(),
            "eq_reference_wav_path": self.input_eq_ref_file.text().strip() if self.chk_eq_match.isChecked() else "",
            "export_sr": int(self.combo_export_sr.currentData() or DEFAULT_SAMPLE_RATE),
            "export_format": fmt,
            "export_channels": int(self.combo_export_ch.currentData() or 1),
        }

        preview = text[:38].replace("\n", " ") + ("..." if len(text) > 38 else "")
        mode_tag = "Роли" if is_multi else profile["name"]
        job_id = self.db.enqueue_job("tts_synthesis", f"{mode_tag}: «{preview}»", payload)
        self._cancel_pending = False
        self.btn_cancel_gen.setEnabled(True)
        self.tts_progress.setValue(0)
        self._set_status(f"Озвучиваем текст (Задача #{job_id})...")
        self.queue_worker.kick()

    def on_job_started(self, job_id: int, title: str) -> None:
        self._cancel_pending = False
        self.btn_cancel_gen.setEnabled(True)
        self.tts_progress.setValue(0)
        self._set_status(f"Озвучиваем текст (Задача #{job_id}): {title}")

    def on_job_progress(self, job_id: int, cur: int, tot: int, msg: str) -> None:
        if not self._cancel_pending:
            self.btn_cancel_gen.setEnabled(True)
        pct = int((cur / max(1, tot)) * 100)
        self.tts_progress.setValue(pct)
        self._set_status(msg)

    def on_job_completed(
        self, job_id: int, out_path: str, dur: float, takes_list: List[str], was_cancelled: bool
    ) -> None:
        self._cancel_pending = False
        if not was_cancelled:
            self.tts_progress.setValue(100)
        prefix = "Остановлено (часть сохранена)!" if was_cancelled else "Озвучка готова!"
        self._set_status(
            f"{prefix} Длительность: {dur:.1f} сек | Файл: {Path(out_path).name}",
            warning=was_cancelled,
        )
        self.refresh_history_table()
        if self.history_table.rowCount() > 0:
            first_item = self.history_table.item(0, 0)
            if first_item is not None:
                rec = first_item.data(Qt.UserRole)
                if isinstance(rec, dict) and "id" in rec:
                    self.current_history_id = int(rec["id"])
        self.take_selector.set_takes(takes_list, selected_idx=0)
        if out_path and Path(out_path).exists() and self.audio_ctrl.transport_bar:
            self.audio_ctrl.transport_bar.set_loaded_file(Path(out_path), Path(out_path).name)
        self.sync_cancel_button_state()

    def on_job_failed(self, job_id: int, err_summary: str) -> None:
        self._cancel_pending = False
        self.tts_progress.setValue(0)
        first_line = err_summary.splitlines()[0] if err_summary else "Неизвестная ошибка"
        self._set_status(f"Ошибка (Задача #{job_id}): {first_line}", warning=True)
        self.sync_cancel_button_state()

    def _on_favorite_take_selected(self, take_idx: int, path_str: str) -> None:
        if self.current_history_id:
            self.db.update_history_selected_take(self.current_history_id, take_idx, path_str)
            self.refresh_history_table()

    def refresh_history_table(self) -> None:
        records = self.db.get_generation_history(limit=40)
        self.history_table.setRowCount(len(records))
        for row, rec in enumerate(records):
            dt_item = QTableWidgetItem(rec.get("created_at", "")[-8:])
            dt_item.setFlags(dt_item.flags() & ~Qt.ItemIsEditable)
            dt_item.setData(Qt.UserRole, rec)

            prof_item = QTableWidgetItem(rec.get("profile_name", "—"))
            prof_item.setFlags(prof_item.flags() & ~Qt.ItemIsEditable)

            dur_val = float(rec.get("duration_sec") or 0.0)
            dur_item = QTableWidgetItem(f"{dur_val:.1f} с")
            dur_item.setFlags(dur_item.flags() & ~Qt.ItemIsEditable)

            takes = rec.get("takes", [])
            takes_item = QTableWidgetItem(f"{len(takes)} шт." if len(takes) > 1 else "1")
            takes_item.setFlags(takes_item.flags() & ~Qt.ItemIsEditable)

            out_p = Path(rec.get("output_path", ""))
            file_item = QTableWidgetItem(out_p.name)
            file_item.setFlags(file_item.flags() & ~Qt.ItemIsEditable)

            self.history_table.setItem(row, 0, dt_item)
            self.history_table.setItem(row, 1, prof_item)
            self.history_table.setItem(row, 2, dur_item)
            self.history_table.setItem(row, 3, takes_item)
            self.history_table.setItem(row, 4, file_item)

    def _on_history_row_clicked(self, item: QTableWidgetItem) -> None:
        rec = self.history_table.item(item.row(), 0).data(Qt.UserRole)
        if not rec:
            return
        self.current_history_id = int(rec["id"])
        takes = rec.get("takes", [])
        sel_t = int(rec.get("selected_take", 0))
        self.take_selector.set_takes(takes, selected_idx=sel_t)
        p = Path(rec.get("output_path", ""))
        if p.exists():
            self.audio_ctrl.toggle_play(p, title_label=p.name)

    def _play_selected_history_item(self) -> None:
        row = self.history_table.currentRow()
        if row < 0:
            return
        rec = self.history_table.item(row, 0).data(Qt.UserRole)
        if rec and Path(rec.get("output_path", "")).exists():
            self.audio_ctrl.toggle_play(
                Path(rec["output_path"]),
                button=self.btn_play_hist,
                default_text="Прослушать",
            )

    def _clear_history(self) -> None:
        self.audio_ctrl.stop()
        self.db.clear_generation_history()
        self.take_selector.setVisible(False)
        self.refresh_history_table()
