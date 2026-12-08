import re
import time
from pathlib import Path
from typing import Callable, List, Optional
from PySide6.QtCore import QTimer, Qt, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config import BASE_DIR, TEMP_DIR
from core.audio_processor import MicrophoneRecorder
from ui.icons import app_icon, set_btn_icon
from ui.theme import safe_copy_file
from ui.widgets.modern_combobox import ModernComboBox
from ui.widgets.transport_bar import SafeAudioPlayerController


class ClipRecordCard(QFrame):
    def __init__(
        self,
        index: int,
        on_start_stop: Callable[["ClipRecordCard"], None],
        on_play: Callable[["ClipRecordCard"], None],
        on_reset: Callable[["ClipRecordCard"], None],
        on_save: Callable[["ClipRecordCard"], None],
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.index = index
        self.on_start_stop = on_start_stop
        self.on_play = on_play
        self.on_reset = on_reset
        self.on_save = on_save

        self.temp_wav_path: Optional[Path] = None
        self.saved_wav_path: Optional[Path] = None
        self.duration_sec: float = 0.0
        self.is_recording: bool = False
        self.is_saved: bool = False

        self._apply_card_style(saved=False, recording=False)
        self._build_ui()

    def _apply_card_style(self, saved: bool, recording: bool) -> None:
        if recording:
            border_color = "#e5484d"
            bg_color = "#1c1316"
        elif saved:
            border_color = "#2fbf8f"
            bg_color = "#122019"
        else:
            border_color = "#242e3b"
            bg_color = "#12161d"

        self.setStyleSheet(
            f"""
            ClipRecordCard {{
                background-color: {bg_color};
                border: 1px solid {border_color};
                border-radius: 10px;
                padding: 8px;
            }}
            """
        )

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        header_row = QHBoxLayout()
        self.lbl_title = QLabel(f"Запись #{self.index}")
        self.lbl_title.setStyleSheet("font-weight: bold; font-size: 14px; color: #89b4fa;")
        header_row.addWidget(self.lbl_title)
        header_row.addStretch()

        self.lbl_status = QLabel("Ожидание записи")
        self.lbl_status.setStyleSheet("color: #94a3b8; font-weight: 600;")
        header_row.addWidget(self.lbl_status)
        layout.addLayout(header_row)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText(
            f"Введите текст для записи #{self.index} (необязательно — если пусто, речь распознается автоматически)..."
        )
        self.text_edit.setMaximumHeight(70)
        self.text_edit.setFont(QFont("Segoe UI", 11))
        layout.addWidget(self.text_edit)

        btn_row = QHBoxLayout()
        self.btn_record = QPushButton(app_icon("mic", "#ffffff"), "Начать запись")
        self.btn_record.setObjectName("primaryBtn")
        self.btn_record.clicked.connect(lambda: self.on_start_stop(self))

        self.btn_play = QPushButton(app_icon("play"), "Прослушать")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(lambda: self.on_play(self))

        self.btn_reset = QPushButton(app_icon("refresh", "#f1949b"), "Сбросить")
        self.btn_reset.setObjectName("dangerBtn")
        self.btn_reset.setEnabled(False)
        self.btn_reset.clicked.connect(lambda: self.on_reset(self))

        self.btn_save = QPushButton(app_icon("check"), "Сохранить (как удачную)")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(lambda: self.on_save(self))

        btn_row.addWidget(self.btn_record)
        btn_row.addWidget(self.btn_play)
        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_save)
        layout.addLayout(btn_row)

    def set_recording_state(self, active: bool) -> None:
        self.is_recording = active
        if active:
            self.btn_record.setText("Остановить запись")
            set_btn_icon(self.btn_record, "stop", "#ffffff")
            self.btn_record.setObjectName("dangerBtn")
            self.btn_play.setEnabled(False)
            self.btn_reset.setEnabled(False)
            self.btn_save.setEnabled(False)
            self.lbl_status.setText("● Идёт запись...")
            self.lbl_status.setStyleSheet("color: #f06a7a; font-weight: bold;")
            self._apply_card_style(saved=False, recording=True)
        else:
            self.btn_record.setText("Начать запись")
            set_btn_icon(self.btn_record, "mic", "#ffffff")
            self.btn_record.setObjectName("primaryBtn")
        self.btn_record.style().unpolish(self.btn_record)
        self.btn_record.style().polish(self.btn_record)

    def set_draft_recorded(self, path: Path, duration: float) -> None:
        self.temp_wav_path = path
        self.duration_sec = duration
        self.is_saved = False
        self.set_recording_state(False)
        self.btn_play.setEnabled(True)
        self.btn_play.setText("Прослушать")
        set_btn_icon(self.btn_play, "play")
        self.btn_reset.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.lbl_status.setText(f"● Дубль записан ({duration:.1f} сек) — нажмите «Сохранить» или перезапишите")
        self.lbl_status.setStyleSheet("color: #facc15; font-weight: 600;")
        self._apply_card_style(saved=False, recording=False)

    def set_saved_state(self, saved_path: Path) -> None:
        self.saved_wav_path = saved_path
        self.is_saved = True
        self.btn_play.setEnabled(True)
        self.btn_reset.setEnabled(True)
        self.btn_save.setEnabled(False)
        self.lbl_status.setText(f"Сохранено: {saved_path.name} ({self.duration_sec:.1f} сек)")
        self.lbl_status.setStyleSheet("color: #34d399; font-weight: bold;")
        self._apply_card_style(saved=True, recording=False)

    def reset_card(self) -> None:
        if self.temp_wav_path and self.temp_wav_path.exists():
            self.temp_wav_path.unlink(missing_ok=True)
        if self.saved_wav_path and self.saved_wav_path.exists():
            self.saved_wav_path.unlink(missing_ok=True)
            txt_companion = self.saved_wav_path.with_suffix(".txt")
            if txt_companion.exists():
                txt_companion.unlink(missing_ok=True)

        self.temp_wav_path = None
        self.saved_wav_path = None
        self.duration_sec = 0.0
        self.is_recording = False
        self.is_saved = False

        self.set_recording_state(False)
        self.btn_play.setEnabled(False)
        self.btn_play.setText("Прослушать")
        set_btn_icon(self.btn_play, "play")
        self.btn_reset.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.lbl_status.setText("Сброшено — готово к новой записи")
        self.lbl_status.setStyleSheet("color: #94a3b8; font-weight: 600;")
        self._apply_card_style(saved=False, recording=False)


class MultiClipRecorderDialog(QDialog):
    mic_level_signal = Signal(float)

    def __init__(
        self,
        recorder: MicrophoneRecorder,
        initial_device_index: Optional[int] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Студия пошаговой записи голоса (Мульти-файловый режим)")
        self.resize(960, 740)

        self.recorder = recorder
        self.initial_device_index = initial_device_index
        self.active_card: Optional[ClipRecordCard] = None
        self.cards: List[ClipRecordCard] = []
        self.target_folder_path: Path = BASE_DIR / "my_voice_records"
        self.result_mode: str = "exit"

        self.record_start_time: float = 0.0
        self.record_timer = QTimer(self)
        self.record_timer.setInterval(200)
        self.record_timer.timeout.connect(self._update_timer_label)

        self.audio_ctrl = SafeAudioPlayerController(self, prefix="dialog")
        self.mic_level_signal.connect(self._update_meter)

        self._build_ui()
        self._refresh_mics(force_rescan=False)
        self._update_folder_preview()

    def _build_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._build_step1_setup_page())
        self.stack.addWidget(self._build_step2_cards_page())
        main_layout.addWidget(self.stack)

    def _build_step1_setup_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        box = QGroupBox("Шаг 1. Настройка пошаговой сессии записи")
        box_layout = QVBoxLayout(box)
        box_layout.setSpacing(12)

        info_lbl = QLabel(
            "Выберите микрофон и укажите, сколько отдельных аудиофайлов вы хотите записать.\n"
            "Каждую карточку можно записать со своим текстом, прослушать и сохранить."
        )
        info_lbl.setStyleSheet("color: #cbd5e1;")
        box_layout.addWidget(info_lbl)

        mic_row = QHBoxLayout()
        mic_row.addWidget(QLabel("Выберите микрофон:"))
        self.mic_combo = ModernComboBox()
        mic_row.addWidget(self.mic_combo, 1)

        self.btn_refresh_mics = QPushButton(app_icon("refresh"), "Обновить список")
        self.btn_refresh_mics.clicked.connect(lambda: self._refresh_mics(force_rescan=True))
        mic_row.addWidget(self.btn_refresh_mics)
        box_layout.addLayout(mic_row)

        count_row = QHBoxLayout()
        count_row.addWidget(QLabel("Количество карточек записи:"))
        self.spin_clip_count = QSpinBox()
        self.spin_clip_count.setRange(1, 50)
        self.spin_clip_count.setValue(5)
        count_row.addWidget(self.spin_clip_count)
        count_row.addStretch()
        box_layout.addLayout(count_row)

        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Название папки (в корне проекта):"))
        self.input_folder_name = QLineEdit(f"voice_records_{int(time.time()) % 10000}")
        self.input_folder_name.textChanged.connect(self._update_folder_preview)
        folder_row.addWidget(self.input_folder_name, 1)
        box_layout.addLayout(folder_row)

        self.lbl_folder_preview = QLabel("")
        self.lbl_folder_preview.setStyleSheet("color: #38bdf8; font-weight: 600;")
        box_layout.addWidget(self.lbl_folder_preview)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_continue = QPushButton(app_icon("arrow_right", "#ffffff"), "Перейти к карточкам записи")
        self.btn_continue.setObjectName("primaryBtn")
        self.btn_continue.setMinimumHeight(38)
        self.btn_continue.clicked.connect(self._go_to_step2)
        btn_row.addWidget(self.btn_continue)
        box_layout.addLayout(btn_row)

        layout.addWidget(box)
        layout.addStretch()
        return page

    def _build_step2_cards_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        top_bar = QFrame()
        top_bar.setStyleSheet(
            "QFrame { background-color: #10151c; border: 1px solid #1f2833; border-radius: 10px; padding: 6px; }"
        )
        top_layout = QVBoxLayout(top_bar)

        row_info = QHBoxLayout()
        self.btn_back = QPushButton(app_icon("arrow_left"), "Назад к настройкам")
        self.btn_back.clicked.connect(self._go_back_to_step1)
        row_info.addWidget(self.btn_back)

        self.lbl_active_mic = QLabel("Микрофон: —")
        self.lbl_active_mic.setStyleSheet("color: #89b4fa; font-weight: 600; border: none;")
        row_info.addWidget(self.lbl_active_mic, 1)

        self.lbl_rec_timer = QLabel("00:00")
        self.lbl_rec_timer.setStyleSheet("color: #f59e0b; font-weight: bold; border: none;")
        row_info.addWidget(self.lbl_rec_timer)

        self.lbl_saved_counter = QLabel("Сохранено: 0 / 0")
        self.lbl_saved_counter.setStyleSheet("color: #34d399; font-weight: bold; border: none;")
        row_info.addWidget(self.lbl_saved_counter)
        top_layout.addLayout(row_info)

        meter_row = QHBoxLayout()
        meter_row.addWidget(QLabel("Уровень сигнала:"))
        self.mic_meter = QProgressBar()
        self.mic_meter.setRange(0, 100)
        meter_row.addWidget(self.mic_meter, 1)
        top_layout.addLayout(meter_row)
        layout.addWidget(top_bar)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.scroll_area.setWidget(self.cards_container)
        layout.addWidget(self.scroll_area, 1)

        bottom_box = QGroupBox("Завершение записи")
        bottom_layout = QVBoxLayout(bottom_box)
        self.lbl_save_location = QLabel("")
        self.lbl_save_location.setStyleSheet("color: #38bdf8; font-weight: bold;")
        bottom_layout.addWidget(self.lbl_save_location)

        actions_row = QHBoxLayout()
        self.btn_finish_profile = QPushButton(app_icon("sparkles", "#ffffff"), "Использовать записи для эталона / эмоции профиля")
        self.btn_finish_profile.setObjectName("primaryBtn")
        self.btn_finish_profile.setMinimumHeight(38)
        self.btn_finish_profile.clicked.connect(lambda: self._finish_with_mode("profile"))

        self.btn_finish_send = QPushButton(app_icon("cap"), "Собрать профиль и подготовить датасет Fine-Tuning")
        self.btn_finish_send.setMinimumHeight(38)
        self.btn_finish_send.clicked.connect(lambda: self._finish_with_mode("send"))

        self.btn_finish_exit = QPushButton(app_icon("logout"), "Просто закрыть")
        self.btn_finish_exit.setMinimumHeight(38)
        self.btn_finish_exit.clicked.connect(self._finish_and_exit_only)

        actions_row.addWidget(self.btn_finish_profile, 2)
        actions_row.addWidget(self.btn_finish_send, 2)
        actions_row.addWidget(self.btn_finish_exit, 1)
        bottom_layout.addLayout(actions_row)
        layout.addWidget(bottom_box)
        return page

    def _refresh_mics(self, force_rescan: bool = False) -> None:
        if self.recorder.recording:
            return
        target_idx = self.mic_combo.currentData() if self.mic_combo.count() > 0 else self.initial_device_index
        devices = MicrophoneRecorder.get_input_devices(refresh=force_rescan)
        self.mic_combo.blockSignals(True)
        self.mic_combo.clear()
        if not devices:
            self.mic_combo.addItem("Системный микрофон по умолчанию", None)
        else:
            sel = 0
            for i, dev in enumerate(devices):
                badge = " ★ [По умолчанию]" if dev["is_default"] else ""
                self.mic_combo.addItem(f"{dev['name']}{badge}", dev["index"])
                if target_idx is not None and dev["index"] == target_idx:
                    sel = i
            self.mic_combo.setCurrentIndex(sel)
        self.mic_combo.blockSignals(False)

    def _sanitize_folder_name(self, raw_name: str) -> str:
        cleaned = re.sub(r'[<>:"/\\|?*]+', "_", raw_name.strip())
        return cleaned if cleaned else "voice_records"

    def _update_folder_preview(self) -> None:
        folder_name = self._sanitize_folder_name(self.input_folder_name.text())
        self.target_folder_path = BASE_DIR / folder_name
        self.lbl_folder_preview.setText(f"Папка сохранения: {self.target_folder_path}")

    def _go_to_step2(self) -> None:
        self._update_folder_preview()
        self.target_folder_path.mkdir(parents=True, exist_ok=True)
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.cards.clear()

        for idx in range(1, self.spin_clip_count.value() + 1):
            card = ClipRecordCard(
                index=idx,
                on_start_stop=self._handle_card_start_stop,
                on_play=self._handle_card_play,
                on_reset=self._handle_card_reset,
                on_save=self._handle_card_save,
                parent=self.cards_container,
            )
            self.cards_layout.addWidget(card)
            self.cards.append(card)

        self.cards_layout.addStretch()
        self.lbl_active_mic.setText(f"Микрофон: {self.mic_combo.currentText()}")
        self._update_saved_status_labels()
        self.stack.setCurrentIndex(1)

    def _go_back_to_step1(self) -> None:
        if self.recorder.recording and self.active_card is not None:
            self._stop_active_recording()
        self.audio_ctrl.stop()
        self.stack.setCurrentIndex(0)

    @Slot(float)
    def _update_meter(self, level: float) -> None:
        self.mic_meter.setValue(int(level * 100))

    def _update_timer_label(self) -> None:
        if self.recorder.recording:
            elapsed = int(time.time() - self.record_start_time)
            self.lbl_rec_timer.setText(f"● {elapsed // 60:02d}:{elapsed % 60:02d}")

    def _stop_active_recording(self) -> None:
        if not self.recorder.recording or self.active_card is None:
            return
        self.record_timer.stop()
        card = self.active_card
        self.active_card = None
        temp_file = TEMP_DIR / f"step_rec_{card.index}_{int(time.time() * 1000)}.wav"
        saved_path, dur = self.recorder.stop(temp_file)
        self.mic_meter.setValue(0)
        self.lbl_rec_timer.setText(f"{int(dur) // 60:02d}:{int(dur) % 60:02d} ({dur:.1f}с)")
        card.set_draft_recorded(saved_path, dur)
        self._update_saved_status_labels()

    def _handle_card_start_stop(self, card: ClipRecordCard) -> None:
        self.audio_ctrl.stop()
        if self.recorder.recording:
            if self.active_card == card:
                self._stop_active_recording()
                return
            self._stop_active_recording()

        try:
            self.record_start_time = time.time()
            self.recorder.start(
                level_callback=lambda lvl: self.mic_level_signal.emit(lvl),
                device_index=self.mic_combo.currentData(),
            )
        except Exception as exc:
            self.recorder.recording = False
            QMessageBox.critical(self, "Ошибка микрофона", f"Не удалось начать запись:\n{exc}")
            return

        self.active_card = card
        card.set_recording_state(True)
        self.record_timer.start()

    def _handle_card_play(self, card: ClipRecordCard) -> None:
        target = card.saved_wav_path if (card.is_saved and card.saved_wav_path) else card.temp_wav_path
        if target and target.exists():
            self.audio_ctrl.toggle_play(target, button=card.btn_play, default_text="Прослушать")

    def _handle_card_reset(self, card: ClipRecordCard) -> None:
        if self.recorder.recording and self.active_card == card:
            self._stop_active_recording()
        self.audio_ctrl.stop()
        card.reset_card()
        self._update_saved_status_labels()

    def _handle_card_save(self, card: ClipRecordCard) -> None:
        if not card.temp_wav_path or not card.temp_wav_path.exists():
            return
        self.target_folder_path.mkdir(parents=True, exist_ok=True)
        dest_wav = self.target_folder_path / f"record_{card.index:02d}.wav"
        safe_copy_file(card.temp_wav_path, dest_wav)

        entered_text = card.text_edit.toPlainText().strip()
        dest_txt = self.target_folder_path / f"record_{card.index:02d}.txt"
        if entered_text:
            dest_txt.write_text(entered_text, encoding="utf-8")
        elif dest_txt.exists():
            dest_txt.unlink(missing_ok=True)

        card.set_saved_state(dest_wav)
        self._update_saved_status_labels()

    def _update_saved_status_labels(self) -> None:
        saved_files = self.get_saved_files()
        total = len(self.cards)
        n_saved = len(saved_files)
        self.lbl_saved_counter.setText(f"Сохранено удачных: {n_saved} из {total}")
        self.lbl_save_location.setText(f"Папка сохранения: {self.target_folder_path} ({n_saved} из {total})")

    def _auto_save_unsaved_drafts_if_confirmed(self) -> None:
        unsaved = [c for c in self.cards if (not c.is_saved and c.temp_wav_path and c.temp_wav_path.exists())]
        if not unsaved:
            return
        ans = QMessageBox.question(
            self,
            "Несохранённые дубли",
            f"Сохранить записанные черновые дубли ({len(unsaved)} шт.) как удачные?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if ans == QMessageBox.Yes:
            for c in unsaved:
                self._handle_card_save(c)

    def get_saved_files(self) -> List[Path]:
        return [
            c.saved_wav_path
            for c in self.cards
            if c.is_saved and c.saved_wav_path is not None and c.saved_wav_path.exists()
        ]

    def _finish_with_mode(self, mode: str) -> None:
        if self.recorder.recording:
            self._stop_active_recording()
        self.audio_ctrl.stop()
        self._auto_save_unsaved_drafts_if_confirmed()
        if not self.get_saved_files():
            QMessageBox.warning(self, "Нет записей", "Сначала запишите и сохраните хотя бы один файл.")
            return
        self.result_mode = mode
        self.accept()

    def _finish_and_exit_only(self) -> None:
        if self.recorder.recording:
            self._stop_active_recording()
        self.audio_ctrl.stop()
        self._auto_save_unsaved_drafts_if_confirmed()
        self.result_mode = "exit"
        self.accept()

    def closeEvent(self, event) -> None:
        if self.recorder.recording:
            self._stop_active_recording()
        self.audio_ctrl.stop()
        super().closeEvent(event)