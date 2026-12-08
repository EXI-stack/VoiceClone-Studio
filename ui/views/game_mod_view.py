import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PySide6.QtCore import QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import (
    BASE_DIR,
    DEFAULT_CFG_STRENGTH,
    DEFAULT_EMOTION_CATEGORIES,
    EQ_MATCHING_LABEL,
    EQ_MATCHING_TOOLTIP,
    EXPORT_CHANNELS,
    EXPORT_FORMATS,
    EXPORT_SAMPLE_RATES,
    MOD_PROJECTS_DIR,
    VOCAL_ISOLATION_LABEL,
    VOCAL_ISOLATION_TOOLTIP,
)
from core.mod_localization import GameModLocalizationEngine
from core.tts_engines import F5TTSRussianEngine, LongFormSynthesizer
from database import DatabaseManager
from ui.icons import app_icon
from ui.theme import open_folder_in_explorer
from ui.widgets.modern_combobox import ModernComboBox
from ui.widgets.take_selector import TakeSelectorWidget
from ui.widgets.transport_bar import SafeAudioPlayerController
from workers.job_queue_worker import ModBatchWorker

try:
    from ui.dialogs.error_dialog import ErrorReportDialog, format_exception_report
except ImportError:
    ErrorReportDialog = None  # type: ignore

    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


class GameModView(QWidget):

    sys_task_started = Signal(str, str, object)
    sys_task_updated = Signal(str, int, str)
    sys_task_finished = Signal(str, bool, str, str)

    def __init__(
        self,
        db: DatabaseManager,
        synthesizer: LongFormSynthesizer,
        audio_ctrl: SafeAudioPlayerController,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.db = db
        self.synthesizer = synthesizer
        self.audio_ctrl = audio_ctrl
        self.mod_engine = GameModLocalizationEngine(db, synthesizer)
        self.current_project_id: Optional[int] = None
        self.current_selected_line_id: Optional[int] = None
        self.batch_worker: Optional[ModBatchWorker] = None
        self._active_workers: List[QThread] = []
        self._current_mod_task_key: str = ""
        self._line_row_map: Dict[int, int] = {}

        self._build_ui()
        self.refresh_projects_list()

    def _show_error(self, title: str, summary: str, full_log: str = "") -> None:
        if ErrorReportDialog is not None:
            dlg = ErrorReportDialog(title, summary, full_log or summary, self)
            dlg.exec()
        else:
            QMessageBox.critical(self, title, summary)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        step1_box = QGroupBox("Шаг 1. Проект русификатора игры и загрузка распакованных файлов / субтитров")
        s1_layout = QVBoxLayout(step1_box)

        proj_row = QHBoxLayout()
        proj_row.addWidget(QLabel("Активный проект:"))
        self.combo_projects = ModernComboBox()
        self.combo_projects.currentIndexChanged.connect(self._on_project_selected)
        proj_row.addWidget(self.combo_projects, 1)

        self.input_new_proj_name = QLineEdit()
        self.input_new_proj_name.setPlaceholderText("Название нового мода/русификатора (например: Cyberpunk_DLC_RU)...")
        proj_row.addWidget(self.input_new_proj_name, 1)

        self.btn_create_proj = QPushButton(app_icon("plus", "#ffffff"), "Создать проект")
        self.btn_create_proj.setObjectName("primaryBtn")
        self.btn_create_proj.clicked.connect(self._create_new_mod_project)
        proj_row.addWidget(self.btn_create_proj)

        self.btn_del_proj = QPushButton(app_icon("trash", "#f1949b"), "Удалить проект")
        self.btn_del_proj.setObjectName("dangerBtn")
        self.btn_del_proj.clicked.connect(self._delete_current_project)
        proj_row.addWidget(self.btn_del_proj)
        s1_layout.addLayout(proj_row)

        paths_row = QHBoxLayout()
        paths_row.addWidget(QLabel("Папка оригинала (EN/PL аудио игры):"))
        self.input_orig_dir = QLineEdit()
        self.input_orig_dir.setPlaceholderText("Укажите папку с распакованными оригинальными аудиофайлами игры...")
        paths_row.addWidget(self.input_orig_dir, 1)

        btn_browse_orig = QPushButton("Обзор...")
        btn_browse_orig.clicked.connect(self._browse_orig_audio_dir)
        paths_row.addWidget(btn_browse_orig)

        paths_row.addWidget(QLabel("Папка вывода русификатора:"))
        self.input_out_dir = QLineEdit()
        paths_row.addWidget(self.input_out_dir, 1)

        btn_browse_out = QPushButton("Обзор...")
        btn_browse_out.clicked.connect(self._browse_output_dir)
        paths_row.addWidget(btn_browse_out)

        btn_open_out = QPushButton(app_icon("folder_open"), "Открыть")
        btn_open_out.clicked.connect(self._open_current_output_dir)
        paths_row.addWidget(btn_open_out)
        s1_layout.addLayout(paths_row)

        imp_row = QHBoxLayout()
        self.btn_import_table = QPushButton(app_icon("file", "#ffffff"), "Импорт таблицы локализации (.CSV / .TSV / .JSON) + Авто-привязка к аудио")
        self.btn_import_table.setObjectName("primaryBtn")
        self.btn_import_table.setToolTip(
            "Загрузить файл субтитров игры. Программа сама сопоставит ID строк с аудиофайлами в папке оригинала\n"
            "и автоматически определит эмоцию каждой реплики (Спокойно, Бой/Крик, Шёпот)!"
        )
        self.btn_import_table.clicked.connect(self._import_localization_table)

        self.btn_scan_folder_only = QPushButton(app_icon("search"), "Создать таблицу напрямую из папки аудиофайлов игры")
        self.btn_scan_folder_only.setToolTip(
            "Если у вас нет готового CSV/JSON файла, программа сама просканирует все аудиофайлы в папке оригинала\n"
            "и создаст таблицу реплик."
        )
        self.btn_scan_folder_only.clicked.connect(self._scan_audio_folder_only)

        self.btn_download_sample = QPushButton(app_icon("download"), "Скачать пример CSV")
        self.btn_download_sample.setToolTip(
            "Сохранить готовый шаблон таблицы локализации (sample_localization.csv или .json)\n"
            "с правильными заголовками колонок и 3 примерами строк для быстрого старта.\n"
            "CSV сохраняется в UTF-8 (с BOM) — корректно открывается в Excel и любых редакторах."
        )
        self.btn_download_sample.clicked.connect(self._download_sample_localization)

        imp_row.addWidget(self.btn_import_table, 3)
        imp_row.addWidget(self.btn_download_sample, 1)
        imp_row.addWidget(self.btn_scan_folder_only, 2)
        s1_layout.addLayout(imp_row)
        layout.addWidget(step1_box)

        step2_box = QGroupBox("Шаг 2. Режим озвучивания (Дубляж / Закадр), доп. опции очистки и игровой формат")
        s2_layout = QVBoxLayout(step2_box)

        row_mix1 = QHBoxLayout()
        row_mix1.addWidget(QLabel("Режим русификатора:"))
        self.combo_mix_mode = ModernComboBox()
        self.combo_mix_mode.addItem(app_icon("clapper"), "Полный дубляж (Полная замена оригинальной дорожки)", "dubbing")
        self.combo_mix_mode.addItem(app_icon("mic"), "Закадровый перевод (Приглушение оригинала игры на фоне)", "voiceover")
        self.combo_mix_mode.setToolTip(
            "• Полный дубляж — сохраняет только чистую сгенерированную русскую речь.\n"
            "• Закадровый перевод — сохраняет оригинальный файл игры (крики, смех, рацию, выстрелы),\n"
            "  плавно приглушая его во время звучания русского перевода."
        )
        row_mix1.addWidget(self.combo_mix_mode, 1)

        row_mix1.addWidget(QLabel("Приглушение оригинала (дБ):"))
        self.spin_ducking = QDoubleSpinBox()
        self.spin_ducking.setRange(-30.0, -4.0)
        self.spin_ducking.setSingleStep(1.0)
        self.spin_ducking.setValue(-14.0)
        row_mix1.addWidget(self.spin_ducking)

        row_mix1.addWidget(QLabel("Дублей на реплику:"))
        self.spin_mod_takes = QSpinBox()
        self.spin_mod_takes.setRange(1, 5)
        self.spin_mod_takes.setValue(1)
        row_mix1.addWidget(self.spin_mod_takes)
        s2_layout.addLayout(row_mix1)

        row_mix2 = QHBoxLayout()
        row_mix2.addWidget(QLabel("Формат:"))
        self.combo_mod_fmt = ModernComboBox()
        for fmt in EXPORT_FORMATS:
            self.combo_mod_fmt.addItem(fmt.upper(), fmt)
        row_mix2.addWidget(self.combo_mod_fmt)

        row_mix2.addWidget(QLabel("Частота:"))
        self.combo_mod_sr = ModernComboBox()
        for sr in EXPORT_SAMPLE_RATES:
            self.combo_mod_sr.addItem(f"{sr} Hz", sr)
        self.combo_mod_sr.setCurrentIndex(1)
        row_mix2.addWidget(self.combo_mod_sr)

        row_mix2.addWidget(QLabel("Каналы:"))
        self.combo_mod_ch = ModernComboBox()
        for lbl_c, ch_n in EXPORT_CHANNELS.items():
            self.combo_mod_ch.addItem(lbl_c, ch_n)
        row_mix2.addWidget(self.combo_mod_ch)
        row_mix2.addStretch()
        s2_layout.addLayout(row_mix2)

        row_opts = QVBoxLayout()
        row_opts.setSpacing(4)
        self.chk_mod_isolation = QCheckBox(VOCAL_ISOLATION_LABEL)
        self.chk_mod_isolation.setChecked(False)
        self.chk_mod_isolation.setToolTip(VOCAL_ISOLATION_TOOLTIP)
        row_opts.addWidget(self.chk_mod_isolation)

        self.chk_mod_eq = QCheckBox(EQ_MATCHING_LABEL)
        self.chk_mod_eq.setChecked(False)
        self.chk_mod_eq.setToolTip(EQ_MATCHING_TOOLTIP)
        row_opts.addWidget(self.chk_mod_eq)
        s2_layout.addLayout(row_opts)
        layout.addWidget(step2_box)

        step3_box = QGroupBox("Шаг 3. Таблица реплик игры (двойной клик для правки перевода или персонажа)")
        s3_layout = QVBoxLayout(step3_box)

        mass_row = QHBoxLayout()
        mass_row.addWidget(QLabel("Массовое назначение режима для выделенных строк:"))
        self.combo_mass_mode = ModernComboBox()
        self.combo_mass_mode.addItem(app_icon("target"), "Авто 1-в-1 (Клонировать тембр и эмоцию из оригинала реплики)", "auto_1to1")
        for p in self.db.get_profiles():
            self.combo_mass_mode.addItem(app_icon("user"), f"Профиль: {p['name']}", int(p["id"]))
        mass_row.addWidget(self.combo_mass_mode, 1)

        btn_apply_mass = QPushButton("Применить к выделенным строкам")
        btn_apply_mass.clicked.connect(self._apply_mass_mode_to_selected)
        mass_row.addWidget(btn_apply_mass)

        btn_save_edits = QPushButton(app_icon("save"), "Сохранить текстовые правки таблицы")
        btn_save_edits.clicked.connect(self._save_table_text_edits)
        mass_row.addWidget(btn_save_edits)
        s3_layout.addLayout(mass_row)

        self.lines_table = QTableWidget(0, 7)
        self.lines_table.setHorizontalHeaderLabels(
            [
                "ID / Путь файла",
                "Персонаж",
                "Русский текст (Субтитры)",
                "Режим клонирования",
                "Авто-эмоция",
                "Статус",
                "Слушать (Ориг / RU)",
            ]
        )
        self.lines_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.lines_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.lines_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.lines_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.lines_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.lines_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.lines_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.lines_table.itemClicked.connect(self._on_line_row_clicked)
        s3_layout.addWidget(self.lines_table, 1)

        self.mod_take_selector = TakeSelectorWidget(self)
        self.mod_take_selector.play_take_requested.connect(
            lambda p_str: self.audio_ctrl.toggle_play(Path(p_str), title_label=Path(p_str).name)
        )
        self.mod_take_selector.favorite_take_selected.connect(self._on_mod_favorite_take_selected)
        s3_layout.addWidget(self.mod_take_selector)

        run_row = QHBoxLayout()
        self.btn_run_all = QPushButton(app_icon("rocket", "#ffffff"), "Озвучить все неозвученные реплики проекта")
        self.btn_run_all.setObjectName("primaryBtn")
        self.btn_run_all.setMinimumHeight(38)
        self.btn_run_all.clicked.connect(lambda: self._start_mod_batch(only_selected=False))

        self.btn_run_selected = QPushButton(app_icon("target"), "Озвучить / Перегенерировать выделенные строки")
        self.btn_run_selected.setMinimumHeight(38)
        self.btn_run_selected.clicked.connect(lambda: self._start_mod_batch(only_selected=True))

        self.btn_stop_mod = QPushButton(app_icon("stop", "#f1949b"), "Остановить пакетную озвучку")
        self.btn_stop_mod.setObjectName("dangerBtn")
        self.btn_stop_mod.setMinimumHeight(38)
        self.btn_stop_mod.setEnabled(False)
        self.btn_stop_mod.clicked.connect(self.mod_engine.request_stop)

        run_row.addWidget(self.btn_run_all, 2)
        run_row.addWidget(self.btn_run_selected, 2)
        run_row.addWidget(self.btn_stop_mod, 1)
        s3_layout.addLayout(run_row)

        prog_row = QHBoxLayout()
        self.mod_progress = QProgressBar()
        prog_row.addWidget(self.mod_progress, 1)
        self.lbl_mod_status = QLabel("Создайте или выберите проект русификатора.")
        prog_row.addWidget(self.lbl_mod_status, 2)
        s3_layout.addLayout(prog_row)

        layout.addWidget(step3_box, 1)

    @staticmethod
    def _format_line_status(status: str) -> str:
        if status == "completed":
            return "Готово"
        if status == "failed":
            return "Ошибка"
        return "Ожидает"

    def _build_audio_cell_widget(self, orig_p: str, out_p: str) -> QWidget:
        w = QWidget()
        hl = QHBoxLayout(w)
        hl.setContentsMargins(2, 2, 2, 2)
        hl.setSpacing(4)

        if orig_p and Path(orig_p).exists():
            b_orig = QPushButton(app_icon("play"), "EN")
            b_orig.setToolTip("Прослушать оригинальный файл игры.")
            b_orig.clicked.connect(
                lambda checked=False, p=orig_p: self.audio_ctrl.toggle_play(
                    Path(p), title_label=f"Оригинал: {Path(p).name}"
                )
            )
            hl.addWidget(b_orig)

        if out_p and Path(out_p).exists():
            b_ru = QPushButton(app_icon("play", "#ffffff"), "RU")
            b_ru.setObjectName("primaryBtn")
            b_ru.setToolTip("Прослушать готовую русскую озвучку реплики.")
            b_ru.clicked.connect(
                lambda checked=False, p=out_p: self.audio_ctrl.toggle_play(
                    Path(p), title_label=f"RU: {Path(p).name}"
                )
            )
            hl.addWidget(b_ru)

        return w

    def _find_row_by_line_id(self, line_db_id: int) -> Optional[int]:
        target_id = int(line_db_id)
        cached_row = self._line_row_map.get(target_id)
        if cached_row is not None and 0 <= cached_row < self.lines_table.rowCount():
            item0 = self.lines_table.item(cached_row, 0)
            ln = item0.data(Qt.UserRole) if item0 is not None else None
            if isinstance(ln, dict) and int(ln.get("id", -1)) == target_id:
                return cached_row

        self._line_row_map.clear()
        found_row: Optional[int] = None
        for r in range(self.lines_table.rowCount()):
            item0 = self.lines_table.item(r, 0)
            ln = item0.data(Qt.UserRole) if item0 is not None else None
            if isinstance(ln, dict) and "id" in ln:
                lid = int(ln["id"])
                self._line_row_map[lid] = r
                if lid == target_id:
                    found_row = r
        return found_row

    def _update_line_row(
        self,
        line_db_id: int,
        status: str,
        output_path: str,
        duration_sec: Optional[float] = None,
        takes_list: Optional[List[str]] = None,
        selected_take: Optional[int] = None,
    ) -> None:
        row = self._find_row_by_line_id(line_db_id)
        if row is None:
            return

        item0 = self.lines_table.item(row, 0)
        ln = dict(item0.data(Qt.UserRole) or {}) if item0 is not None else {}
        ln["status"] = status
        ln["output_path"] = output_path
        if duration_sec is not None:
            ln["duration_sec"] = float(duration_sec)
        if takes_list is not None:
            ln["takes"] = [str(p) for p in takes_list]
        elif output_path and not ln.get("takes"):
            ln["takes"] = [output_path]
        if selected_take is not None:
            ln["selected_take"] = int(selected_take)

        if item0 is not None:
            item0.setData(Qt.UserRole, ln)

        st_label = self._format_line_status(status)
        st_item = self.lines_table.item(row, 5)
        if st_item is None:
            st_item = QTableWidgetItem(st_label)
            st_item.setFlags(st_item.flags() & ~Qt.ItemIsEditable)
            self.lines_table.setItem(row, 5, st_item)
        else:
            st_item.setText(st_label)

        orig_p = str(ln.get("orig_audio_path") or "")
        self.lines_table.setCellWidget(row, 6, self._build_audio_cell_widget(orig_p, output_path))

        if self.current_selected_line_id == int(line_db_id):
            self.mod_take_selector.set_takes(
                ln.get("takes", []),
                selected_idx=int(ln.get("selected_take", 0)),
            )

    def refresh_profiles(self) -> None:
        self.combo_mass_mode.clear()
        self.combo_mass_mode.addItem(app_icon("target"), "Авто 1-в-1 (Клонировать тембр и эмоцию из оригинала реплики)", "auto_1to1")
        for p in self.db.get_profiles():
            self.combo_mass_mode.addItem(app_icon("user"), f"Профиль: {p['name']}", int(p["id"]))

    def refresh_projects_list(self, select_id: Optional[int] = None) -> None:
        projects = self.db.get_mod_projects()
        self.combo_projects.blockSignals(True)
        self.combo_projects.clear()
        sel_idx = 0
        for idx, pr in enumerate(projects):
            self.combo_projects.addItem(app_icon("gamepad"), pr['name'], pr)
            if select_id and int(pr["id"]) == int(select_id):
                sel_idx = idx
        self.combo_projects.blockSignals(False)
        if projects:
            self.combo_projects.setCurrentIndex(sel_idx)
            self._on_project_selected()
        else:
            self.current_project_id = None
            self.current_selected_line_id = None
            self._line_row_map.clear()
            self.lines_table.setRowCount(0)
            self.mod_take_selector.set_takes([], selected_idx=0)

    def _create_new_mod_project(self) -> None:
        name = self.input_new_proj_name.text().strip() or f"GameMod_{int(time.time()) % 10000}"
        out_dir = self.input_out_dir.text().strip() or str(MOD_PROJECTS_DIR / name)
        orig_dir = self.input_orig_dir.text().strip()
        try:
            pid = self.db.create_mod_project(
                name=name,
                game_title=name,
                orig_audio_dir=orig_dir,
                output_dir=out_dir,
            )
            self.input_new_proj_name.clear()
            self.refresh_projects_list(select_id=pid)
        except Exception as exc:
            summary, full_log = format_exception_report("Создание проекта русификатора", exc)
            self._show_error("Ошибка создания проекта", summary, full_log)

    def _delete_current_project(self) -> None:
        if not self.current_project_id:
            return
        self.db.delete_mod_project(self.current_project_id)
        self.refresh_projects_list()

    def _on_project_selected(self) -> None:
        pr = self.combo_projects.currentData()
        if not pr:
            return
        self.current_project_id = int(pr["id"])
        self.current_selected_line_id = None
        self.mod_take_selector.set_takes([], selected_idx=0)
        self.input_orig_dir.setText(pr.get("orig_audio_dir", ""))
        self.input_out_dir.setText(pr.get("output_dir", ""))
        self.chk_mod_isolation.setChecked(bool(pr.get("vocal_isolation", 0)))
        self.chk_mod_eq.setChecked(bool(pr.get("eq_matching", 0)))
        self.spin_mod_takes.setValue(int(pr.get("takes_count", 1)))
        self._load_project_lines()

    def _browse_orig_audio_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с оригинальными аудиофайлами игры", str(BASE_DIR))
        if folder:
            self.input_orig_dir.setText(folder)

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку вывода русификатора", str(MOD_PROJECTS_DIR))
        if folder:
            self.input_out_dir.setText(folder)

    def _open_current_output_dir(self) -> None:
        out_str = self.input_out_dir.text().strip()
        if out_str:
            open_folder_in_explorer(Path(out_str))

    def _download_sample_localization(self) -> None:
        out_dir_text = self.input_out_dir.text().strip()
        if out_dir_text and Path(out_dir_text).is_dir():
            default_dir = Path(out_dir_text)
        elif MOD_PROJECTS_DIR.exists():
            default_dir = MOD_PROJECTS_DIR
        else:
            default_dir = BASE_DIR

        default_file = default_dir / "sample_localization.csv"
        file_p, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Сохранить пример таблицы локализации",
            str(default_file),
            "CSV таблица (*.csv);;JSON таблица (*.json)",
        )
        if not file_p:
            return

        target_path = Path(file_p)
        filter_is_json = "json" in (selected_filter or "").lower()
        if target_path.suffix.lower() not in (".csv", ".json"):
            target_path = target_path.with_suffix(".json" if filter_is_json else ".csv")
        elif filter_is_json and target_path.name.lower() == "sample_localization.csv":
            target_path = target_path.with_suffix(".json")

        try:
            saved_path = GameModLocalizationEngine.export_sample_localization_file(target_path)
            self.lbl_mod_status.setText(f"Пример таблицы локализации сохранён: {saved_path.name}")

            msg_box = QMessageBox(self)
            msg_box.setIcon(QMessageBox.Information)
            msg_box.setWindowTitle("Пример таблицы сохранён")
            msg_box.setText(
                f"Файл-шаблон успешно создан:\n{saved_path}\n\n"
                "Структура колонок:\n"
                "• id — имя или относительный путь оригинального аудиофайла игры\n"
                "• character — имя персонажа (для авто-привязки к профилю голоса)\n"
                "• ru_text — русский перевод реплики (можно ставить ударения знаком +)\n"
                "• orig_text — оригинальный текст (необязательно, ускоряет клонирование)\n"
                "• emotion — эмоция реплики (определяется автоматически, если не задана)"
            )
            btn_open_folder = msg_box.addButton("Открыть папку", QMessageBox.ActionRole)
            msg_box.addButton("ОК", QMessageBox.AcceptRole)
            msg_box.exec()
            if msg_box.clickedButton() == btn_open_folder:
                open_folder_in_explorer(saved_path.parent)
        except Exception as exc:
            summary, full_log = format_exception_report("Сохранение примера таблицы локализации", exc)
            self._show_error("Ошибка сохранения примера таблицы", summary, full_log)

    def _import_localization_table(self) -> None:
        if not self.current_project_id:
            self._create_new_mod_project()
        if not self.current_project_id:
            return
        file_p, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите таблицу субтитров игры (.CSV, .TSV, .JSON)",
            str(BASE_DIR),
            "Localization Tables (*.csv *.tsv *.json *.txt)",
        )
        if not file_p:
            return
        orig_dir_str = self.input_orig_dir.text().strip()
        orig_dir = Path(orig_dir_str) if orig_dir_str else None
        try:
            lines = GameModLocalizationEngine.parse_localization_file(
                table_path=Path(file_p),
                orig_audio_dir=orig_dir,
                profiles=self.db.get_profiles(),
            )
            if not lines:
                QMessageBox.warning(self, "Таблица пуста", "Не удалось извлечь строки перевода из файла.")
                return
            self.db.bulk_insert_mod_lines(self.current_project_id, lines)
            self._load_project_lines()
            self.lbl_mod_status.setText(f"Импортировано реплик: {len(lines)} шт.")
        except Exception as exc:
            summary, full_log = format_exception_report("Импорт таблицы локализации", exc)
            self._show_error("Ошибка импорта таблицы", summary, full_log)

    def _scan_audio_folder_only(self) -> None:
        if not self.current_project_id:
            self._create_new_mod_project()
        orig_dir_str = self.input_orig_dir.text().strip()
        if not orig_dir_str or not Path(orig_dir_str).exists():
            QMessageBox.warning(self, "Папка не выбрана", "Сначала укажите папку с оригинальными аудиофайлами игры.")
            return
        try:
            lines = GameModLocalizationEngine.build_lines_from_audio_folder_only(Path(orig_dir_str))
            if not lines:
                QMessageBox.warning(self, "Файлы не найдены", "В папке не обнаружено поддерживаемых аудиофайлов.")
                return
            self.db.bulk_insert_mod_lines(self.current_project_id, lines)
            self._load_project_lines()
            self.lbl_mod_status.setText(f"Добавлено аудиофайлов из папки: {len(lines)} шт.")
        except Exception as exc:
            summary, full_log = format_exception_report("Сканирование папки аудиофайлов игры", exc)
            self._show_error("Ошибка сканирования папки", summary, full_log)

    def _load_project_lines(self) -> None:
        if not self.current_project_id:
            return
        lines = self.db.get_mod_lines(self.current_project_id)
        profiles_by_id = {p["id"]: p["name"] for p in self.db.get_profiles()}

        self._line_row_map.clear()
        self.lines_table.setUpdatesEnabled(False)
        try:
            self.lines_table.setRowCount(len(lines))

            for row, ln in enumerate(lines):
                self._line_row_map[int(ln["id"])] = row

                id_item = QTableWidgetItem(ln.get("relative_audio_path") or ln.get("line_id", ""))
                id_item.setData(Qt.UserRole, ln)
                id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)

                char_item = QTableWidgetItem(ln.get("character_name", ""))
                ru_item = QTableWidgetItem(ln.get("ru_text", ""))

                if ln.get("clone_mode") == "profile" and ln.get("assigned_profile_id") in profiles_by_id:
                    mode_str = profiles_by_id[ln["assigned_profile_id"]]
                else:
                    mode_str = "Авто 1-в-1 (из оригинала)"
                mode_item = QTableWidgetItem(mode_str)
                mode_item.setFlags(mode_item.flags() & ~Qt.ItemIsEditable)

                emo_item = QTableWidgetItem(ln.get("emotion_category", DEFAULT_EMOTION_CATEGORIES[0]))
                emo_item.setFlags(emo_item.flags() & ~Qt.ItemIsEditable)

                st_item = QTableWidgetItem(self._format_line_status(ln.get("status", "pending")))
                st_item.setFlags(st_item.flags() & ~Qt.ItemIsEditable)

                self.lines_table.setItem(row, 0, id_item)
                self.lines_table.setItem(row, 1, char_item)
                self.lines_table.setItem(row, 2, ru_item)
                self.lines_table.setItem(row, 3, mode_item)
                self.lines_table.setItem(row, 4, emo_item)
                self.lines_table.setItem(row, 5, st_item)
                self.lines_table.setCellWidget(
                    row,
                    6,
                    self._build_audio_cell_widget(
                        str(ln.get("orig_audio_path") or ""),
                        str(ln.get("output_path") or ""),
                    ),
                )
        finally:
            self.lines_table.setUpdatesEnabled(True)

    def _on_line_row_clicked(self, item: QTableWidgetItem) -> None:
        ln = self.lines_table.item(item.row(), 0).data(Qt.UserRole)
        if not ln:
            return
        self.current_selected_line_id = int(ln["id"])
        self.mod_take_selector.set_takes(ln.get("takes", []), selected_idx=int(ln.get("selected_take", 0)))

    def _on_mod_favorite_take_selected(self, take_idx: int, path_str: str) -> None:
        if not self.current_selected_line_id or not self.current_project_id:
            return
        all_lines = self.db.get_mod_lines(self.current_project_id)
        game_target = GameModLocalizationEngine.activate_selected_take(
            db=self.db,
            line_db_id=self.current_selected_line_id,
            take_idx=take_idx,
            take_path_str=path_str,
            all_lines=all_lines,
        )
        if game_target is not None:
            self._update_line_row(
                line_db_id=self.current_selected_line_id,
                status="completed",
                output_path=str(game_target),
                selected_take=take_idx,
            )
            self.lbl_mod_status.setText(
                f"Дубль #{take_idx + 1} выбран и записан в игровой файл: {game_target.name}"
            )

    def _apply_mass_mode_to_selected(self) -> None:
        rows = {idx.row() for idx in self.lines_table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, "Выбор строк", "Выделите нужные строки в таблице.")
            return
        mode_data = self.combo_mass_mode.currentData()
        profiles_by_id = {int(p["id"]): p["name"] for p in self.db.get_profiles()}

        for r in rows:
            item0 = self.lines_table.item(r, 0)
            ln = dict(item0.data(Qt.UserRole) or {}) if item0 is not None else None
            if not ln or "id" not in ln:
                continue
            if mode_data == "auto_1to1":
                self.db.update_mod_line(int(ln["id"]), clone_mode="auto_1to1", assigned_profile_id=0)
                ln["clone_mode"] = "auto_1to1"
                ln["assigned_profile_id"] = None
                mode_str = "Авто 1-в-1 (из оригинала)"
            else:
                prof_id = int(mode_data)
                self.db.update_mod_line(int(ln["id"]), clone_mode="profile", assigned_profile_id=prof_id)
                ln["clone_mode"] = "profile"
                ln["assigned_profile_id"] = prof_id
                mode_str = profiles_by_id.get(prof_id, "Авто 1-в-1 (из оригинала)")

            item0.setData(Qt.UserRole, ln)
            mode_item = self.lines_table.item(r, 3)
            if mode_item is not None:
                mode_item.setText(mode_str)

    def _save_table_text_edits(self) -> None:
        for r in range(self.lines_table.rowCount()):
            item0 = self.lines_table.item(r, 0)
            ln = item0.data(Qt.UserRole) if item0 is not None else None
            if not ln:
                continue
            char_t = self.lines_table.item(r, 1).text().strip()
            ru_t = self.lines_table.item(r, 2).text().strip()
            self.db.update_mod_line(int(ln["id"]), ru_text=ru_t, character_name=char_t)
            ln["character_name"] = char_t
            ln["ru_text"] = ru_t
            item0.setData(Qt.UserRole, ln)
        self.lbl_mod_status.setText("Текстовые изменения в таблице сохранены.")

    def _start_mod_batch(self, only_selected: bool = False) -> None:
        if self.batch_worker is not None and self.batch_worker.isRunning():
            QMessageBox.information(self, "Процесс уже запущен", "Пакетная озвучка уже выполняется.")
            return
        if not self.current_project_id:
            return
        self._save_table_text_edits()
        self.db.update_mod_project_settings(
            project_id=self.current_project_id,
            mix_mode=self.combo_mix_mode.currentData() or "dubbing",
            ducking_db=self.spin_ducking.value(),
            eq_matching=self.chk_mod_eq.isChecked(),
            vocal_isolation=self.chk_mod_isolation.isChecked(),
            export_sr=int(self.combo_mod_sr.currentData() or 24000),
            export_format=self.combo_mod_fmt.currentData() or "wav",
            export_channels=int(self.combo_mod_ch.currentData() or 1),
            takes_count=self.spin_mod_takes.value(),
        )

        projects = {p["id"]: p for p in self.db.get_mod_projects()}
        proj = projects.get(self.current_project_id)
        if not proj:
            return

        all_lines = self.db.get_mod_lines(self.current_project_id)
        if only_selected:
            sel_rows = {idx.row() for idx in self.lines_table.selectedIndexes()}
            selected_ids = {int(self.lines_table.item(r, 0).data(Qt.UserRole)["id"]) for r in sel_rows}
            target_lines = [ln for ln in all_lines if int(ln["id"]) in selected_ids]
        else:
            target_lines = [ln for ln in all_lines if ln.get("status") != "completed"]
            if not target_lines:
                target_lines = all_lines

        if not target_lines:
            QMessageBox.information(self, "Нет строк", "Выберите строки для озвучивания.")
            return

        self.btn_run_all.setEnabled(False)
        self.btn_run_selected.setEnabled(False)
        self.btn_stop_mod.setEnabled(True)
        self.mod_progress.setValue(0)

        task_key = f"mod_batch_{int(time.time() * 1000)}"
        self._current_mod_task_key = task_key
        self.sys_task_started.emit(
            task_key,
            f"Озвучка мода «{proj['name']}» ({len(target_lines)} реплик)",
            self.mod_engine.request_stop,
        )

        worker = ModBatchWorker(
            mod_engine=self.mod_engine,
            project=proj,
            lines_to_process=target_lines,
            engine_name=F5TTSRussianEngine.name,
            speed=1.0,
            nfe_step=32,
            cfg_strength=DEFAULT_CFG_STRENGTH,
            apply_accents=True,
        )
        self.batch_worker = worker
        self._active_workers.append(worker)
        worker.progress.connect(self._on_mod_progress)
        worker.line_done.connect(self._on_mod_line_done)
        worker.finished_ok.connect(self._on_mod_finished)
        worker.failed.connect(self._on_mod_failed)
        worker.finished.connect(
            lambda: self._active_workers.remove(worker) if worker in self._active_workers else None
        )
        worker.start()

    @Slot(int, str, str, float, object)
    def _on_mod_line_done(
        self,
        line_db_id: int,
        status: str,
        output_path: str,
        duration_sec: float,
        takes_obj: object,
    ) -> None:
        takes_list = (
            [str(p) for p in takes_obj]
            if isinstance(takes_obj, (list, tuple))
            else ([output_path] if output_path else [])
        )
        self._update_line_row(
            line_db_id=line_db_id,
            status=status,
            output_path=output_path,
            duration_sec=duration_sec,
            takes_list=takes_list,
            selected_take=0,
        )

    @Slot(int, int, str)
    def _on_mod_progress(self, cur: int, tot: int, msg: str) -> None:
        self.mod_progress.setMaximum(max(1, tot))
        self.mod_progress.setValue(cur)
        self.lbl_mod_status.setText(msg)
        pct = int((cur / max(1, tot)) * 100)
        if self._current_mod_task_key:
            self.sys_task_updated.emit(self._current_mod_task_key, pct, msg)

    @Slot(int)
    def _on_mod_finished(self, count: int) -> None:
        self.btn_run_all.setEnabled(True)
        self.btn_run_selected.setEnabled(True)
        self.btn_stop_mod.setEnabled(False)
        self.mod_progress.setValue(self.mod_progress.maximum())
        msg = f"Пакетная озвучка завершена! Успешно озвучено реплик: {count} шт."
        self.lbl_mod_status.setText(msg)
        if self._current_mod_task_key:
            self.sys_task_finished.emit(self._current_mod_task_key, True, msg, "")

    @Slot(str)
    def _on_mod_failed(self, err: str) -> None:
        self.btn_run_all.setEnabled(True)
        self.btn_run_selected.setEnabled(True)
        self.btn_stop_mod.setEnabled(False)
        full_log = getattr(self.batch_worker, "last_error_log", "") or err
        if self._current_mod_task_key:
            self.sys_task_finished.emit(self._current_mod_task_key, False, err, full_log)
        self._show_error("Ошибка пакетной озвучки мода", err, full_log)
