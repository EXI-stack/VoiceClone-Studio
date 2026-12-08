from typing import Any, Callable, Dict, List, Optional
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from api_server import BackgroundAPIServer
from config import APP_VERSION, cleanup_temp_dir
from core.audio_processor import MicrophoneRecorder
from core.model_manager import (
    MIN_BASE_PACK_DISK_FREE_GB,
    MIN_RECOMMENDED_DISK_FREE_GB,
    ModelAndVRAMManager,
)
from core.trainer import VoiceTrainerPipeline
from core.tts_engines import LongFormSynthesizer
from database import DatabaseManager
from ui.icons import (
    ICON_ACCENT,
    ICON_DANGER,
    ICON_SUCCESS,
    ICON_WARNING,
    app_icon,
)
from ui.theme import APP_STYLESHEET, apply_fusion_dark_palette
from ui.views.game_mod_view import GameModView
from ui.views.lexicon_view import LexiconView
from ui.views.models_vram_view import ModelLicenseDialog, ModelsVRAMView
from ui.views.studio_tts_view import StudioTTSView
from ui.views.voice_bank_view import VoiceBankView

try:
    from ui.views.api_view import APIView
except ImportError:
    from ui.views.api_views import APIView  # type: ignore

from ui.widgets.job_drawer import JobQueueDialog
from ui.widgets.transport_bar import GlobalTransportBar, SafeAudioPlayerController
from workers.finetune_worker import ModelPackDownloadWorker
from workers.job_queue_worker import AsyncJobQueueWorker

try:
    from ui.dialogs.error_dialog import ErrorReportDialog
except ImportError:
    ErrorReportDialog = None  # type: ignore


class PreFlightCheckDialog(QDialog):
    """Диалог проверки системы при первом запуске (Pre-flight Check)."""

    def __init__(
        self,
        report: Dict[str, Any],
        start_install_cb: Callable[[List[Dict[str, Any]], "PreFlightCheckDialog"], bool],
        is_install_running: bool = False,
        already_completed: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"VoiceClone Studio {APP_VERSION} — Проверка системы (Pre-flight Check)")
        self.setMinimumWidth(640)
        self.setMaximumWidth(760)
        self._report = report
        self._start_install_cb = start_install_cb
        self._install_active = is_install_running

        self._build_ui(already_completed=already_completed)
        self._populate_report(report)
        if is_install_running:
            self.set_install_in_progress(0, "Установка базового пакета уже выполняется в фоне...")

    @staticmethod
    def _status_visual(status: str) -> tuple[str, str, str]:
        if status == "ok":
            return "check_circle", ICON_SUCCESS, "#2fbf8f"
        if status == "fail":
            return "x_circle", ICON_DANGER, "#f06a7a"
        return "alert", ICON_WARNING, "#fbbf24"

    def _build_ui(self, already_completed: bool = False) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # Заголовок
        header = QHBoxLayout()
        header.setSpacing(12)

        lbl_logo = QLabel()
        lbl_logo.setPixmap(app_icon("rocket", ICON_ACCENT, 28).pixmap(28, 28))
        lbl_logo.setFixedSize(34, 34)
        lbl_logo.setAlignment(Qt.AlignCenter)
        header.addWidget(lbl_logo)

        head_text = QVBoxLayout()
        head_text.setSpacing(2)
        lbl_title = QLabel("Проверка окружения перед началом работы")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: 800; color: #ffffff;")
        head_text.addWidget(lbl_title)

        lbl_sub = QLabel(
            "Диагностика NVIDIA GPU / CUDA, свободного места на дисках (минимум 8 ГБ) "
            "и наличия базового комплекта нейросетей."
        )
        lbl_sub.setWordWrap(True)
        lbl_sub.setStyleSheet("font-size: 12px; color: #8d97a5;")
        head_text.addWidget(lbl_sub)
        header.addLayout(head_text, 1)
        root.addLayout(header)

        # Карточка 1: GPU / CUDA
        self.gpu_card = QFrame()
        self.gpu_card.setObjectName("cardFrame")
        gpu_lay = QHBoxLayout(self.gpu_card)
        gpu_lay.setContentsMargins(12, 10, 12, 10)
        gpu_lay.setSpacing(10)

        self.lbl_gpu_icon = QLabel()
        self.lbl_gpu_icon.setFixedSize(26, 26)
        self.lbl_gpu_icon.setAlignment(Qt.AlignCenter)
        gpu_lay.addWidget(self.lbl_gpu_icon, 0, Qt.AlignTop)

        gpu_col = QVBoxLayout()
        gpu_col.setSpacing(3)
        lbl_gpu_hdr = QLabel("Видеокарта NVIDIA GPU и CUDA")
        lbl_gpu_hdr.setStyleSheet("font-size: 12px; font-weight: 700; color: #8d97a5;")
        gpu_col.addWidget(lbl_gpu_hdr)

        self.lbl_gpu_summary = QLabel()
        self.lbl_gpu_summary.setWordWrap(True)
        self.lbl_gpu_summary.setStyleSheet("font-size: 13px; font-weight: 700;")
        gpu_col.addWidget(self.lbl_gpu_summary)

        self.lbl_gpu_detail = QLabel()
        self.lbl_gpu_detail.setWordWrap(True)
        self.lbl_gpu_detail.setStyleSheet("font-size: 12px; color: #cbd5e1;")
        gpu_col.addWidget(self.lbl_gpu_detail)

        gpu_lay.addLayout(gpu_col, 1)
        root.addWidget(self.gpu_card)

        # Карточка 2: Дисковое пространство (C:/D: и диск проекта)
        self.disk_card = QFrame()
        self.disk_card.setObjectName("cardFrame")
        disk_lay = QHBoxLayout(self.disk_card)
        disk_lay.setContentsMargins(12, 10, 12, 10)
        disk_lay.setSpacing(10)

        self.lbl_disk_icon = QLabel()
        self.lbl_disk_icon.setFixedSize(26, 26)
        self.lbl_disk_icon.setAlignment(Qt.AlignCenter)
        disk_lay.addWidget(self.lbl_disk_icon, 0, Qt.AlignTop)

        disk_col = QVBoxLayout()
        disk_col.setSpacing(4)
        lbl_disk_hdr = QLabel(f"Свободное место на диске (рекомендуется ≥ {MIN_RECOMMENDED_DISK_FREE_GB:.0f} ГБ)")
        lbl_disk_hdr.setStyleSheet("font-size: 12px; font-weight: 700; color: #8d97a5;")
        disk_col.addWidget(lbl_disk_hdr)

        self.lbl_disk_summary = QLabel()
        self.lbl_disk_summary.setWordWrap(True)
        self.lbl_disk_summary.setStyleSheet("font-size: 13px; font-weight: 700;")
        disk_col.addWidget(self.lbl_disk_summary)

        self.drives_container = QVBoxLayout()
        self.drives_container.setSpacing(4)
        disk_col.addLayout(self.drives_container)

        self.lbl_models_dir = QLabel()
        self.lbl_models_dir.setWordWrap(True)
        self.lbl_models_dir.setStyleSheet("font-size: 11px; color: #7d8999;")
        disk_col.addWidget(self.lbl_models_dir)

        disk_lay.addLayout(disk_col, 1)
        root.addWidget(self.disk_card)

        # Карточка 3: Базовый пакет моделей (2 ГБ)
        self.pack_card = QFrame()
        self.pack_card.setObjectName("highlightCard")
        pack_lay = QVBoxLayout(self.pack_card)
        pack_lay.setContentsMargins(12, 10, 12, 12)
        pack_lay.setSpacing(8)

        pack_top = QHBoxLayout()
        pack_top.setSpacing(8)
        self.lbl_pack_icon = QLabel()
        self.lbl_pack_icon.setFixedSize(24, 24)
        self.lbl_pack_icon.setAlignment(Qt.AlignCenter)
        pack_top.addWidget(self.lbl_pack_icon)

        self.lbl_pack_title = QLabel("Базовый комплект нейросетей (~2 ГБ)")
        self.lbl_pack_title.setStyleSheet("font-size: 13px; font-weight: 800; color: #ffffff;")
        pack_top.addWidget(self.lbl_pack_title, 1)

        self.lbl_pack_badge = QLabel()
        pack_top.addWidget(self.lbl_pack_badge)
        pack_lay.addLayout(pack_top)

        self.models_list_layout = QVBoxLayout()
        self.models_list_layout.setSpacing(4)
        pack_lay.addLayout(self.models_list_layout)

        self.lbl_pack_license_note = QLabel(
            "Примечание: F5-TTS Russian использует лицензию CC-BY-NC 4.0 (только некоммерческое использование). "
            "Перед началом загрузки откроется подтверждение лицензий."
        )
        self.lbl_pack_license_note.setWordWrap(True)
        self.lbl_pack_license_note.setStyleSheet("font-size: 11px; color: #9aa7b8;")
        pack_lay.addWidget(self.lbl_pack_license_note)

        # Прогресс установки
        self.install_progress = QProgressBar()
        self.install_progress.setRange(0, 100)
        self.install_progress.setValue(0)
        self.install_progress.setFixedHeight(20)
        self.install_progress.setVisible(False)
        pack_lay.addWidget(self.install_progress)

        self.lbl_install_status = QLabel("")
        self.lbl_install_status.setWordWrap(True)
        self.lbl_install_status.setStyleSheet("font-size: 12px; color: #38bdf8; font-weight: 600;")
        self.lbl_install_status.setVisible(False)
        pack_lay.addWidget(self.lbl_install_status)

        root.addWidget(self.pack_card)

        # Флаг "не показывать снова"
        self.chk_dont_show = QCheckBox("Больше не показывать проверку при запуске (можно открыть позже в верхней панели)")
        self.chk_dont_show.setChecked(True if not already_completed else True)
        root.addWidget(self.chk_dont_show)

        # Нижние кнопки
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_install_base = QPushButton(
            app_icon("download", "#ffffff"),
            "Установить базовые модели (2 ГБ)",
        )
        self.btn_install_base.setObjectName("successBtn")
        self.btn_install_base.setMinimumHeight(38)
        self.btn_install_base.clicked.connect(self._on_install_clicked)
        btn_row.addWidget(self.btn_install_base)

        btn_row.addStretch()

        self.btn_close = QPushButton("Продолжить без загрузки")
        self.btn_close.setMinimumHeight(38)
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)

        root.addLayout(btn_row)

    @staticmethod
    def _clear_layout(lay: QVBoxLayout) -> None:
        while lay.count():
            child = lay.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
            elif child.layout() is not None:
                PreFlightCheckDialog._clear_layout(child.layout())  # type: ignore[arg-type]

    def _populate_report(self, report: Dict[str, Any]) -> None:
        self._report = report

        # GPU
        gpu = report["gpu"]
        g_icon, g_ic_col, g_txt_col = self._status_visual(gpu["status"])
        self.lbl_gpu_icon.setPixmap(app_icon(g_icon, g_ic_col, 22).pixmap(22, 22))
        self.lbl_gpu_summary.setText(gpu["summary"])
        self.lbl_gpu_summary.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {g_txt_col};")
        self.lbl_gpu_detail.setText(gpu["detail"])

        # Disk
        disk = report["disk"]
        d_icon, d_ic_col, d_txt_col = self._status_visual(disk["status"])
        self.lbl_disk_icon.setPixmap(app_icon(d_icon, d_ic_col, 22).pixmap(22, 22))
        self.lbl_disk_summary.setText(disk["summary"])
        self.lbl_disk_summary.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {d_txt_col};")
        self.lbl_models_dir.setText(f"Папка хранения моделей: {disk['models_dir']}")

        self._clear_layout(self.drives_container)
        for drv in disk.get("drives", []):
            row_w = QWidget()
            row_h = QHBoxLayout(row_w)
            row_h.setContentsMargins(0, 0, 0, 0)
            row_h.setSpacing(8)

            tag = " [папка моделей]" if drv.get("is_app_drive") else ""
            if drv.get("exists"):
                ok_flag = bool(drv.get("meets_min"))
                dot_col = "#2fbf8f" if ok_flag else "#fbbf24"
                text = (
                    f"Диск {drv['label']}{tag} — свободно {drv['free_gb']:.1f} ГБ "
                    f"из {drv['total_gb']:.1f} ГБ (занято {drv['used_percent']}%)"
                )
            else:
                dot_col = "#6d7684"
                text = f"Диск {drv['label']}{tag} — не обнаружен"

            lbl_dot = QLabel("●")
            lbl_dot.setStyleSheet(f"color: {dot_col}; font-size: 11px;")
            lbl_dot.setFixedWidth(12)
            row_h.addWidget(lbl_dot)

            lbl_drv = QLabel(text)
            lbl_drv.setStyleSheet("font-size: 12px; color: #d6dce4;")
            row_h.addWidget(lbl_drv, 1)
            self.drives_container.addWidget(row_w)

        # Base models pack
        pack = report["base_pack"]
        all_dl = bool(pack["all_downloaded"])
        p_icon, p_ic_col, _ = self._status_visual("ok" if all_dl else "warn")
        self.lbl_pack_icon.setPixmap(
            app_icon(p_icon if all_dl else "box", p_ic_col if all_dl else ICON_ACCENT, 20).pixmap(20, 20)
        )

        if all_dl:
            self.lbl_pack_badge.setText("Установлены")
            self.lbl_pack_badge.setStyleSheet(
                "background-color: #112922; border: 1px solid #24785b; border-radius: 6px; "
                "padding: 2px 8px; color: #5fd3ae; font-size: 11px; font-weight: 700;"
            )
        else:
            miss_gb = pack["missing_mb"] / 1024.0
            self.lbl_pack_badge.setText(f"К загрузке: ~{miss_gb:.2f} ГБ")
            self.lbl_pack_badge.setStyleSheet(
                "background-color: #162436; border: 1px solid #355c8a; border-radius: 6px; "
                "padding: 2px 8px; color: #93c5fd; font-size: 11px; font-weight: 700;"
            )

        self._clear_layout(self.models_list_layout)
        for item in pack["items"]:
            m_row = QWidget()
            m_h = QHBoxLayout(m_row)
            m_h.setContentsMargins(0, 1, 0, 1)
            m_h.setSpacing(8)

            st_col = "#2fbf8f" if item["is_downloaded"] else "#8d97a5"
            st_lbl = "Готова" if item["is_downloaded"] else f"~{item['size_mb']} МБ"

            lbl_name = QLabel(f"• {item['name']} — {item['role']}")
            lbl_name.setStyleSheet("font-size: 12px; color: #e8ecf2;")
            m_h.addWidget(lbl_name, 1)

            lic_col = "#fbbf24" if item["is_non_commercial"] else "#5fd3ae"
            lbl_lic = QLabel(f"[{item['license_badge']}]")
            lbl_lic.setStyleSheet(f"font-size: 11px; font-weight: 700; color: {lic_col};")
            m_h.addWidget(lbl_lic)

            lbl_st = QLabel(st_lbl)
            lbl_st.setStyleSheet(f"font-size: 11px; font-weight: 700; color: {st_col};")
            lbl_st.setMinimumWidth(68)
            lbl_st.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            m_h.addWidget(lbl_st)

            self.models_list_layout.addWidget(m_row)

        if not self._install_active:
            if all_dl:
                self.btn_install_base.setText("Базовые модели уже установлены")
                self.btn_install_base.setEnabled(False)
                self.btn_close.setText("Начать работу")
            else:
                self.btn_install_base.setText("Установить базовые модели (2 ГБ)")
                self.btn_install_base.setEnabled(True)
                self.btn_close.setText("Продолжить без загрузки")

    def _on_install_clicked(self) -> None:
        pack = self._report["base_pack"]
        missing = list(pack.get("missing_items", []))
        if not missing:
            return

        disk = self._report["disk"]
        app_free_gb = float(disk.get("app_free_gb", 0.0))
        if app_free_gb < MIN_BASE_PACK_DISK_FREE_GB:
            ans = QMessageBox.warning(
                self,
                "Мало свободного места на диске",
                f"На диске {disk['app_drive_label']} свободно всего {app_free_gb:.1f} ГБ "
                f"(требуется минимум {MIN_BASE_PACK_DISK_FREE_GB:.1f} ГБ для базового пакета "
                f"и {MIN_RECOMMENDED_DISK_FREE_GB:.0f} ГБ для комфортной работы).\n\n"
                "Всё равно попробовать запустить скачивание?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        if not ModelLicenseDialog.confirm_batch(
            missing,
            parent=self,
            dialog_title="Лицензии базового пакета моделей (2 ГБ)",
        ):
            return

        started = self._start_install_cb(missing, self)
        if started:
            self.set_install_in_progress(2, "Запуск загрузки базового пакета моделей...")

    def set_install_in_progress(self, pct: int, message: str) -> None:
        self._install_active = True
        self.install_progress.setVisible(True)
        self.lbl_install_status.setVisible(True)
        self.install_progress.setValue(max(0, min(100, int(pct))))
        self.lbl_install_status.setText(message)
        self.lbl_install_status.setStyleSheet("font-size: 12px; color: #38bdf8; font-weight: 600;")
        self.btn_install_base.setEnabled(False)
        self.btn_install_base.setText("Установка базовых моделей...")
        self.btn_close.setText("Свернуть в фон и начать работу")

    def on_install_finished(self, ok: bool, message: str, updated_report: Dict[str, Any]) -> None:
        self._install_active = False
        self._populate_report(updated_report)
        self.install_progress.setVisible(True)
        self.lbl_install_status.setVisible(True)
        self.install_progress.setValue(100 if ok else 0)
        color = "#2fbf8f" if ok else "#f06a7a"
        self.lbl_install_status.setStyleSheet(f"font-size: 12px; color: {color}; font-weight: 700;")
        self.lbl_install_status.setText(message)
        self.btn_close.setText("Начать работу")

    def should_suppress_next_time(self) -> bool:
        return self.chk_dont_show.isChecked()


class VoiceCloneMainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        cleanup_temp_dir()

        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_fusion_dark_palette(app)

        self.setWindowTitle(
            f"VoiceClone Studio {APP_VERSION} — Клонирование голоса, Озвучка текста и Мастер русификаторов"
        )
        self.setMinimumSize(1020, 660)

        screen = QGuiApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1380, int(avail.width() * 0.92))
            h = min(880, int(avail.height() * 0.90))
            self.resize(w, h)
            self.move(
                avail.x() + (avail.width() - w) // 2,
                avail.y() + (avail.height() - h) // 2,
            )
        else:
            self.resize(1380, 880)

        self.setStyleSheet(APP_STYLESHEET)

        self.db = DatabaseManager()
        self.recorder = MicrophoneRecorder()
        self.synthesizer = LongFormSynthesizer()
        self.trainer = VoiceTrainerPipeline(whisper_size=self.db.get_setting("whisper_size", "small"))
        self.api_server = BackgroundAPIServer(self.db, self.synthesizer)
        self.audio_ctrl = SafeAudioPlayerController(self, prefix="main")

        self.queue_worker = AsyncJobQueueWorker(self.db, self.synthesizer)
        self.queue_dialog = JobQueueDialog(self.db, self)
        self.queue_dialog.play_requested.connect(
            lambda p: self.audio_ctrl.toggle_play(p, title_label="Из очереди задач")
        )
        self.queue_dialog.cancel_active_requested.connect(self.queue_worker.cancel_current_job)
        self.queue_dialog.tasks_changed.connect(self._on_queue_changed)

        self._base_pack_worker: Optional[ModelPackDownloadWorker] = None
        self._preflight_dialog: Optional[PreFlightCheckDialog] = None
        self._preflight_checked_once = False

        self.nav_buttons: List[QPushButton] = []
        self._build_ui()
        self._connect_signals()

        self.vram_timer = QTimer(self)
        self.vram_timer.setInterval(2500)
        self.vram_timer.timeout.connect(self._update_vram_header)
        self.vram_timer.start()
        self._update_vram_header()

        QTimer.singleShot(250, self._maybe_run_preflight_check)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(10)

        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 4, 10, 4)
        top_layout.setSpacing(12)

        self.lbl_brand = QLabel("Мои голоса")
        self.lbl_brand.setStyleSheet("font-size: 16px; font-weight: 800; color: #ffffff;")
        top_layout.addWidget(self.lbl_brand)

        self.lbl_page_hint = QLabel("Шаг 1: Создайте или выберите голос")
        self.lbl_page_hint.setStyleSheet("color: #8d97a5; font-size: 12px; padding-left: 6px;")
        top_layout.addWidget(self.lbl_page_hint)

        top_layout.addStretch()

        self.lbl_vram = QLabel("Проверка GPU/VRAM...")
        self.lbl_vram.setStyleSheet("color: #22d3ee; font-weight: 700;")
        top_layout.addWidget(self.lbl_vram)

        self.btn_preflight = QPushButton(app_icon("check_circle"), "Диагностика")
        self.btn_preflight.setToolTip(
            "Открыть проверку системы (Pre-flight Check): GPU/CUDA, место на диске и базовый пакет моделей."
        )
        self.btn_preflight.clicked.connect(lambda: self.show_preflight_dialog(force=True))
        top_layout.addWidget(self.btn_preflight)

        self.btn_free_vram = QPushButton(app_icon("broom"), "Очистить VRAM")
        self.btn_free_vram.setToolTip("Мгновенно выгрузить неиспользуемые нейросети из видеопамяти.")
        self.btn_free_vram.clicked.connect(self._on_quick_free_vram)
        top_layout.addWidget(self.btn_free_vram)

        self.btn_open_queue = QPushButton(app_icon("tasks", "#ffffff"), "Задачи")
        self.btn_open_queue.setObjectName("primaryBtn")
        self.btn_open_queue.setToolTip(
            "Открыть диспетчер фоновых задач (озвучка, нарезка датасета, обучение, скачивание моделей)."
        )
        self.btn_open_queue.clicked.connect(self._show_queue_dialog)
        top_layout.addWidget(self.btn_open_queue)

        root_layout.addWidget(top_bar)

        mid_layout = QHBoxLayout()
        mid_layout.setSpacing(12)

        sidebar = QFrame()
        sidebar.setObjectName("sidebarFrame")
        sidebar.setFixedWidth(235)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(10, 10, 10, 12)
        sb_layout.setSpacing(6)

        brand_card = QFrame()
        brand_card.setObjectName("sidebarBrandCard")
        brand_lay = QHBoxLayout(brand_card)
        brand_lay.setContentsMargins(12, 12, 12, 12)
        brand_lay.setSpacing(10)

        lbl_logo_icon = QLabel()
        lbl_logo_icon.setPixmap(app_icon("waveform", ICON_ACCENT, 26).pixmap(26, 26))
        lbl_logo_icon.setFixedSize(30, 30)
        lbl_logo_icon.setAlignment(Qt.AlignCenter)
        brand_lay.addWidget(lbl_logo_icon)

        brand_text_col = QVBoxLayout()
        brand_text_col.setSpacing(1)
        lbl_logo_title = QLabel("VoiceClone")
        lbl_logo_title.setStyleSheet("font-size: 16px; font-weight: 800; color: #ffffff;")
        brand_text_col.addWidget(lbl_logo_title)

        lbl_logo_sub = QLabel(f"AI AUDIO STUDIO {APP_VERSION}")
        lbl_logo_sub.setStyleSheet(
            "font-size: 9px; font-weight: 700; color: #7f96b8; letter-spacing: 1.2px;"
        )
        brand_text_col.addWidget(lbl_logo_sub)
        brand_lay.addLayout(brand_text_col)
        brand_lay.addStretch()
        sb_layout.addWidget(brand_card)
        sb_layout.addSpacing(6)

        lbl_main_sec = QLabel("ОСНОВНАЯ РАБОТА")
        lbl_main_sec.setStyleSheet(
            "color: #5d6673; font-size: 10px; font-weight: 700; letter-spacing: 1px; padding: 4px 6px;"
        )
        sb_layout.addWidget(lbl_main_sec)

        primary_nav_items = [
            ("mic", "Мои голоса", "Запись или загрузка образца голоса, клонирование и библиотека профилей"),
            ("speaker", "Озвучка текста", "Простая озвучка любого текста, книг и диалогов выбранным голосом"),
            ("gamepad", "Моды для игр", "Пошаговое создание русификаторов игр (Авто 1-в-1, Дубляж, Закадр)"),
        ]

        for idx, (icon_name, title, tip) in enumerate(primary_nav_items):
            btn = QPushButton(app_icon(icon_name), title)
            btn.setObjectName("navBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, i=idx: self.switch_page(i))
            sb_layout.addWidget(btn)
            self.nav_buttons.append(btn)

        sb_layout.addStretch()

        sep_line = QFrame()
        sep_line.setFrameShape(QFrame.HLine)
        sep_line.setStyleSheet("background-color: #1f2833; border: none; max-height: 1px; margin: 4px 0px;")
        sb_layout.addWidget(sep_line)

        lbl_util_sec = QLabel("ИНСТРУМЕНТЫ И СИСТЕМА")
        lbl_util_sec.setStyleSheet(
            "color: #5d6673; font-size: 10px; font-weight: 700; letter-spacing: 1px; padding: 4px 6px;"
        )
        sb_layout.addWidget(lbl_util_sec)

        utility_nav_items = [
            (3, "book", "Словарь ударений", "Правила произношения сложных слов, имён и игрового лора"),
            (4, "cpu", "Модели и память", "Управление моделями в стиле LM Studio, выбор Whisper и контроль VRAM"),
            (5, "plug", "Локальный API", "Сервер озвучки для подключения к LM Studio и внешним программам"),
        ]

        for idx, icon_name, title, tip in utility_nav_items:
            btn = QPushButton(app_icon(icon_name), title)
            btn.setObjectName("utilNavBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, i=idx: self.switch_page(i))
            sb_layout.addWidget(btn)
            self.nav_buttons.append(btn)

        mid_layout.addWidget(sidebar)

        self.pages_stack = QStackedWidget()
        self.pages_stack.setObjectName("pagesStack")
        self.pages_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.voice_bank_view = VoiceBankView(
            self.db, self.recorder, self.trainer, self.synthesizer, self.audio_ctrl, self
        )
        self.studio_tts_view = StudioTTSView(
            self.db, self.synthesizer, self.queue_worker, self.audio_ctrl, self
        )
        self.game_mod_view = GameModView(self.db, self.synthesizer, self.audio_ctrl, self)
        self.lexicon_view = LexiconView(self.db, self)
        self.models_vram_view = ModelsVRAMView(
            self.db, self.synthesizer, asr_engine=self.trainer.asr, parent=self
        )
        self.api_view = APIView(self.api_server, self)

        for view in (
            self.voice_bank_view,
            self.studio_tts_view,
            self.game_mod_view,
            self.lexicon_view,
            self.models_vram_view,
            self.api_view,
        ):
            self.pages_stack.addWidget(self._wrap_page(view))

        mid_layout.addWidget(self.pages_stack, 1)
        root_layout.addLayout(mid_layout, 1)

        self.transport_bar = GlobalTransportBar(self.audio_ctrl, self)
        root_layout.addWidget(self.transport_bar)

        existing_profiles = self.db.get_profiles()
        self.switch_page(1 if existing_profiles else 0)

    def _wrap_page(self, page_widget: QWidget) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setObjectName("pageScroll")
        scroll.viewport().setObjectName("pageViewport")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        page_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        scroll.setWidget(page_widget)
        return scroll

    def _connect_signals(self) -> None:
        self.voice_bank_view.profiles_updated.connect(self.studio_tts_view.refresh_profiles_and_emotions)
        self.voice_bank_view.profiles_updated.connect(self.game_mod_view.refresh_profiles)
        self.voice_bank_view.profiles_updated.connect(self.models_vram_view.refresh_catalog)

        if hasattr(self.voice_bank_view, "use_profile_requested"):
            self.voice_bank_view.use_profile_requested.connect(self.switch_to_studio_with_profile)

        self.voice_bank_view.sys_task_started.connect(self.queue_dialog.start_system_task)
        self.voice_bank_view.sys_task_updated.connect(self.queue_dialog.update_system_task)
        self.voice_bank_view.sys_task_finished.connect(
            lambda k, ok, msg, *extra: self.queue_dialog.finish_system_task(
                k, ok, msg, error_log=(extra[0] if extra else "")
            )
        )

        self.models_vram_view.sys_task_started.connect(self.queue_dialog.start_system_task)
        self.models_vram_view.sys_task_updated.connect(self.queue_dialog.update_system_task)
        self.models_vram_view.sys_task_finished.connect(
            lambda k, ok, msg, *extra: self.queue_dialog.finish_system_task(
                k, ok, msg, error_log=(extra[0] if extra else "")
            )
        )

        if hasattr(self.game_mod_view, "sys_task_started"):
            self.game_mod_view.sys_task_started.connect(self.queue_dialog.start_system_task)
            self.game_mod_view.sys_task_updated.connect(self.queue_dialog.update_system_task)
            self.game_mod_view.sys_task_finished.connect(
                lambda k, ok, msg, *extra: self.queue_dialog.finish_system_task(
                    k, ok, msg, error_log=(extra[0] if extra else "")
                )
            )

        if hasattr(self.studio_tts_view, "create_voice_requested"):
            self.studio_tts_view.create_voice_requested.connect(self.switch_to_new_voice)

        if hasattr(self.studio_tts_view, "open_lexicon_requested"):
            self.studio_tts_view.open_lexicon_requested.connect(self.open_lexicon_quick_dialog)

        self.queue_worker.job_started.connect(self.studio_tts_view.on_job_started)
        self.queue_worker.job_progress.connect(self.studio_tts_view.on_job_progress)
        self.queue_worker.job_completed.connect(self.studio_tts_view.on_job_completed)
        self.queue_worker.job_failed.connect(self._on_queue_job_failed)
        self.queue_worker.queue_changed.connect(self._on_queue_changed)
        self.queue_worker.queue_changed.connect(self.studio_tts_view.sync_cancel_button_state)
        self.queue_worker.finished.connect(self.studio_tts_view.sync_cancel_button_state)

        self.transport_bar.file_trimmed.connect(self._on_transport_file_trimmed)

    def _maybe_run_preflight_check(self) -> None:
        if self._preflight_checked_once:
            return
        self._preflight_checked_once = True
        if self.db.get_setting("preflight_completed", "") != "1":
            self.show_preflight_dialog(force=False)

    def show_preflight_dialog(self, force: bool = False) -> None:
        report = ModelAndVRAMManager.run_preflight_checks(
            min_free_gb=MIN_RECOMMENDED_DISK_FREE_GB,
            synthesizer=self.synthesizer,
            asr_engine=self.trainer.asr,
        )
        is_running = bool(self._base_pack_worker is not None and self._base_pack_worker.isRunning())
        already_completed = self.db.get_setting("preflight_completed", "") == "1"

        dlg = PreFlightCheckDialog(
            report=report,
            start_install_cb=self._start_base_models_install,
            is_install_running=is_running,
            already_completed=already_completed,
            parent=self,
        )
        self._preflight_dialog = dlg
        dlg.exec()
        self._preflight_dialog = None

        if dlg.should_suppress_next_time():
            self.db.set_setting("preflight_completed", "1")
        elif force:
            self.db.set_setting("preflight_completed", "0")

    def _start_base_models_install(
        self,
        models_to_install: List[Dict[str, Any]],
        dlg: Optional[PreFlightCheckDialog] = None,
    ) -> bool:
        if self._base_pack_worker is not None and self._base_pack_worker.isRunning():
            return False

        task_id = "preflight_base_models_pack"
        worker = ModelPackDownloadWorker(models_to_install)
        self._base_pack_worker = worker

        self.queue_dialog.start_system_task(
            task_id,
            f"Установка базового пакета моделей ({len(models_to_install)} шт., ~2 ГБ)",
            worker.request_cancel,
        )
        self.models_vram_view.lbl_status.setText("Установка базового пакета моделей (~2 ГБ)...")

        def _on_progress(pct: int, msg: str) -> None:
            self.queue_dialog.update_system_task(task_id, pct, msg)
            self.models_vram_view.lbl_status.setText(msg)
            if self._preflight_dialog is not None:
                self._preflight_dialog.set_install_in_progress(pct, msg)

        def _on_model_done(_key: str, _msg: str) -> None:
            self.models_vram_view.refresh_catalog()

        def _on_finished(summary_msg: str) -> None:
            self._base_pack_worker = None
            self.queue_dialog.finish_system_task(task_id, True, summary_msg, "")
            self.models_vram_view.lbl_status.setText(summary_msg)
            self.models_vram_view.refresh_catalog()
            if self._preflight_dialog is not None:
                updated = ModelAndVRAMManager.run_preflight_checks(
                    min_free_gb=MIN_RECOMMENDED_DISK_FREE_GB,
                    synthesizer=self.synthesizer,
                    asr_engine=self.trainer.asr,
                )
                self._preflight_dialog.on_install_finished(True, summary_msg, updated)

        def _on_failed(err_summary: str) -> None:
            full_log = getattr(worker, "last_error_log", "") or err_summary
            self._base_pack_worker = None
            self.queue_dialog.finish_system_task(task_id, False, err_summary, full_log)
            self.models_vram_view.lbl_status.setText(f"Ошибка установки базовых моделей: {err_summary}")
            self.models_vram_view.refresh_catalog()
            if self._preflight_dialog is not None:
                updated = ModelAndVRAMManager.run_preflight_checks(
                    min_free_gb=MIN_RECOMMENDED_DISK_FREE_GB,
                    synthesizer=self.synthesizer,
                    asr_engine=self.trainer.asr,
                )
                self._preflight_dialog.on_install_finished(False, f"Ошибка: {err_summary}", updated)
            if ErrorReportDialog is not None:
                err_dlg = ErrorReportDialog(
                    "Ошибка установки базового пакета моделей",
                    err_summary,
                    full_log,
                    self._preflight_dialog or self,
                )
                err_dlg.exec()
            else:
                QMessageBox.critical(self._preflight_dialog or self, "Ошибка установки", err_summary)

        worker.progress.connect(_on_progress)
        worker.model_done.connect(_on_model_done)
        worker.finished_ok.connect(_on_finished)
        worker.failed.connect(_on_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        return True

    def _on_queue_job_failed(self, job_id: int, err_summary: str) -> None:
        if hasattr(self.studio_tts_view, "on_job_failed"):
            self.studio_tts_view.on_job_failed(job_id, err_summary)
        else:
            self.studio_tts_view.lbl_tts_status.setText(f"Ошибка задачи #{job_id}: {err_summary}")
            self.studio_tts_view.tts_progress.setValue(0)

        full_log = getattr(self.queue_worker, "last_error_log", "") or err_summary
        if full_log and "Отменено" not in err_summary and ErrorReportDialog is not None:
            dlg = ErrorReportDialog(
                f"Ошибка синтеза речи (Задача #{job_id})",
                err_summary,
                full_log,
                self,
            )
            dlg.exec()

    def _on_transport_file_trimmed(self, cropped_path_str: str, new_dur: float) -> None:
        if hasattr(self.voice_bank_view, "on_external_file_trimmed"):
            self.voice_bank_view.on_external_file_trimmed(cropped_path_str, new_dur)

    def switch_page(self, index: int) -> None:
        self.pages_stack.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if index == 3:
            self.lexicon_view.refresh_table()
        elif index == 4:
            self.models_vram_view.refresh_catalog()

        titles = {
            0: "Мои голоса",
            1: "Студия озвучки",
            2: "Моды для игр",
            3: "Словарь ударений",
            4: "Модели и VRAM",
            5: "Локальный API",
        }
        hints = {
            0: "Запишите свой голос или загрузите аудиофайл → затем нажмите «Озвучить этим голосом»",
            1: "Выберите голос → введите текст → нажмите «Озвучить текст»",
            2: "Загрузите папку игры или CSV/JSON → выберите режим → запустите пакетную озвучку",
            3: "Словарь ударений и правильного произношения сложных слов",
            4: "Управление локальными нейросетями (скачивание, загрузка в VRAM, удаление) в стиле LM Studio",
            5: "Локальный OpenAI-совместимый сервер озвучки",
        }
        self.lbl_brand.setText(titles.get(index, "VoiceClone Studio"))
        self.lbl_page_hint.setText(hints.get(index, ""))

    def switch_to_studio_with_profile(self, profile_id: int) -> None:
        self.studio_tts_view.refresh_profiles_and_emotions()
        combo = self.studio_tts_view.tts_profile_combo
        for idx in range(combo.count()):
            data = combo.itemData(idx)
            if isinstance(data, dict) and int(data.get("id", -1)) == int(profile_id):
                combo.setCurrentIndex(idx)
                break
        self.switch_page(1)
        self.studio_tts_view.tts_text_edit.setFocus()

    def switch_to_new_voice(self) -> None:
        self.switch_page(0)
        self.voice_bank_view.reset_editor_to_new()
        self.voice_bank_view.input_profile_name.setFocus()

    def open_lexicon_quick_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Словарь ударений и игрового лора")
        dlg.resize(780, 520)
        lay = QVBoxLayout(dlg)
        temp_lex = LexiconView(self.db, dlg)
        lay.addWidget(temp_lex)
        dlg.exec()
        if hasattr(self.lexicon_view, "refresh_table"):
            self.lexicon_view.refresh_table()

    def _update_vram_header(self) -> None:
        st = ModelAndVRAMManager.get_vram_status()
        self.lbl_vram.setText(st["formatted"])

    def _on_quick_free_vram(self) -> None:
        msg = ModelAndVRAMManager.free_all_vram(
            synthesizer=self.synthesizer,
            asr_engine=self.trainer.asr,
        )
        self._update_vram_header()
        if self.pages_stack.currentIndex() == 4:
            self.models_vram_view.lbl_status.setText(msg)
            self.models_vram_view.refresh_catalog()

    def _on_queue_changed(self) -> None:
        active = self.queue_dialog.active_count()
        self.btn_open_queue.setText(
            f"Задачи ({active})" if active > 0 else "Задачи"
        )
        if self.queue_dialog.isVisible():
            self.queue_dialog.refresh_table()

    def _show_queue_dialog(self) -> None:
        self.queue_dialog.refresh_table()
        self.queue_dialog.show()
        self.queue_dialog.raise_()

    def closeEvent(self, event) -> None:
        self.vram_timer.stop()
        self.audio_ctrl.stop()
        if self._base_pack_worker is not None and self._base_pack_worker.isRunning():
            try:
                self._base_pack_worker.request_cancel()
                self._base_pack_worker.wait(1500)
            except Exception:
                pass
        try:
            self.queue_worker.stop()
            if self.queue_worker.isRunning():
                self.queue_worker.wait(2500)
        except Exception:
            pass
        if self.api_server.is_running:
            self.api_server.stop()
        ModelAndVRAMManager.free_all_vram(
            synthesizer=self.synthesizer,
            asr_engine=self.trainer.asr,
        )
        cleanup_temp_dir()
        event.accept()
