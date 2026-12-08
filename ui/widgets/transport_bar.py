from pathlib import Path
from typing import Optional
from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config import OUTPUTS_DIR, TEMP_DIR
from core.audio_processor import AudioPreprocessor
from ui.icons import app_icon, set_btn_icon
from ui.theme import open_folder_in_explorer, safe_copy_file
from ui.widgets.waveform_widget import WaveformWidget


class SafeAudioPlayerController:

    def __init__(self, parent: QWidget, prefix: str = "main"):
        self.parent = parent
        self.prefix = prefix
        self.player = QMediaPlayer(parent)
        self.audio_output = QAudioOutput(parent)
        self.audio_output.setVolume(1.0)
        self.player.setAudioOutput(self.audio_output)

        self._slot_idx = 0
        self._active_path: Optional[Path] = None
        self._active_button: Optional[QPushButton] = None
        self._active_default_text: str = ""
        self._active_default_icon = None
        self.transport_bar: Optional["GlobalTransportBar"] = None

        self.player.playbackStateChanged.connect(self._on_playback_state_changed)
        self.player.mediaStatusChanged.connect(self._on_media_status_changed)
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)

    def attach_transport_bar(self, bar: "GlobalTransportBar") -> None:
        self.transport_bar = bar

    def _reset_active_button(self) -> None:
        if self._active_button is not None:
            try:
                if self._active_default_text:
                    self._active_button.setText(self._active_default_text)
                if self._active_default_icon is not None:
                    self._active_button.setIcon(self._active_default_icon)
            except RuntimeError:
                pass
        self._active_button = None
        self._active_default_text = ""
        self._active_default_icon = None

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.StoppedState:
            self._reset_active_button()
        if self.transport_bar is not None:
            self.transport_bar.update_play_state(state == QMediaPlayer.PlayingState)

    def _on_media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if status in (QMediaPlayer.EndOfMedia, QMediaPlayer.InvalidMedia):
            self._reset_active_button()
            if self.transport_bar is not None:
                self.transport_bar.update_play_state(False)

    def _on_position_changed(self, pos_ms: int) -> None:
        if self.transport_bar is not None:
            self.transport_bar.update_position(pos_ms, self.player.duration())

    def _on_duration_changed(self, dur_ms: int) -> None:
        if self.transport_bar is not None:
            self.transport_bar.update_position(self.player.position(), dur_ms)

    def stop(self) -> None:
        self._reset_active_button()
        if self.player.playbackState() != QMediaPlayer.StoppedState:
            self.player.stop()
        self.player.setSource(QUrl())
        if self.transport_bar is not None:
            self.transport_bar.update_play_state(False)

    def seek_ratio(self, ratio: float) -> None:
        dur = self.player.duration()
        if dur > 0:
            self.player.setPosition(int(dur * max(0.0, min(1.0, ratio))))

    def toggle_play(
        self,
        file_path: Optional[Path],
        button: Optional[QPushButton] = None,
        default_text: str = "",
        title_label: str = "",
    ) -> None:
        if not file_path or not Path(file_path).exists():
            return

        file_path = Path(file_path)
        resolved = file_path.resolve()
        is_playing_same = (
            self.player.playbackState() == QMediaPlayer.PlayingState
            and self._active_path == resolved
        )

        if is_playing_same:
            self.stop()
            return

        self.stop()

        self._slot_idx = (self._slot_idx + 1) % 4
        slot_file = TEMP_DIR / f"_playback_{self.prefix}_slot_{self._slot_idx}{file_path.suffix or '.wav'}"
        try:
            play_target = safe_copy_file(file_path, slot_file)
        except Exception:
            play_target = file_path

        if button is not None:
            self._active_button = button
            self._active_default_text = default_text or button.text()
            self._active_default_icon = button.icon()
            button.setText("Остановить")
            set_btn_icon(button, "stop")

        self._active_path = resolved
        if self.transport_bar is not None:
            self.transport_bar.set_loaded_file(file_path, title_label or file_path.name)

        self.player.setSource(QUrl.fromLocalFile(str(play_target)))
        self.player.play()


class GlobalTransportBar(QFrame):

    file_trimmed = Signal(str, float)

    def __init__(self, audio_ctrl: SafeAudioPlayerController, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.audio_ctrl = audio_ctrl
        self.audio_ctrl.attach_transport_bar(self)
        self.current_file: Optional[Path] = None
        self._is_collapsed: bool = True

        self.setStyleSheet(
            """
            GlobalTransportBar {
                background-color: #10151c;
                border: 1px solid #1f2833;
                border-radius: 11px;
                padding: 3px 8px;
            }
            """
        )
        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 4, 6, 4)
        root_layout.setSpacing(0)

        # Компактная свёрнутая панель (активна, пока не загружен первый аудиофайл или плеер свёрнут)
        self._collapsed_widget = QWidget(self)
        c_layout = QHBoxLayout(self._collapsed_widget)
        c_layout.setContentsMargins(4, 2, 4, 2)
        c_layout.setSpacing(10)

        c_icon = QLabel()
        c_icon.setPixmap(app_icon("speaker", "#64748b", 14).pixmap(14, 14))
        c_layout.addWidget(c_icon)

        self.lbl_collapsed_status = QLabel("Плеер свёрнут — аудиофайл не загружен")
        self.lbl_collapsed_status.setStyleSheet("color: #8d97a5; font-size: 12px;")
        c_layout.addWidget(self.lbl_collapsed_status)
        c_layout.addStretch()

        self.btn_expand_player = QPushButton("Развернуть плеер")
        self.btn_expand_player.setVisible(False)
        self.btn_expand_player.setToolTip("Развернуть панель аудиоплеера и звуковую волну.")
        self.btn_expand_player.clicked.connect(lambda: self._set_collapsed(False))
        c_layout.addWidget(self.btn_expand_player)

        self.btn_collapsed_open_outputs = QPushButton(app_icon("folder_open"), "Папка")
        self.btn_collapsed_open_outputs.setToolTip(f"Открыть папку со всеми готовыми озвучками ({OUTPUTS_DIR}).")
        self.btn_collapsed_open_outputs.clicked.connect(lambda: open_folder_in_explorer(OUTPUTS_DIR))
        c_layout.addWidget(self.btn_collapsed_open_outputs)

        root_layout.addWidget(self._collapsed_widget)

        # Полная развёрнутая панель плеера
        self._expanded_widget = QWidget(self)
        layout = QHBoxLayout(self._expanded_widget)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(12)

        left_col = QVBoxLayout()
        left_col.setSpacing(2)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.btn_play_pause = QPushButton(app_icon("play", "#ffffff"), "Прослушать")
        self.btn_play_pause.setObjectName("primaryBtn")
        self.btn_play_pause.setMinimumWidth(120)
        self.btn_play_pause.setToolTip("Воспроизвести или остановить выбранный аудиофайл.")
        self.btn_play_pause.clicked.connect(self._on_play_pause_clicked)
        btn_row.addWidget(self.btn_play_pause)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setStyleSheet("color: #22d3ee; font-weight: 700;")
        btn_row.addWidget(self.lbl_time)
        left_col.addLayout(btn_row)

        self.lbl_track = QLabel("Аудиофайл не выбран")
        self.lbl_track.setStyleSheet("color: #9494ad; font-size: 12px;")
        self.lbl_track.setFixedWidth(240)
        left_col.addWidget(self.lbl_track)
        layout.addLayout(left_col)

        self.waveform = WaveformWidget(self)
        self.waveform.seek_requested.connect(self.audio_ctrl.seek_ratio)
        self.waveform.trim_changed.connect(self._on_trim_markers_changed)
        layout.addWidget(self.waveform, 1)

        right_col = QHBoxLayout()
        right_col.setSpacing(6)

        self.btn_apply_trim = QPushButton(app_icon("scissors", "#ffffff"), "Обрезать края")
        self.btn_apply_trim.setObjectName("warningBtn")
        self.btn_apply_trim.setEnabled(False)
        self.btn_apply_trim.setVisible(False)
        self.btn_apply_trim.setToolTip(
            "Отрезать края текущего аудиофайла по оранжевым маркерам на звуковой волне.\n"
            "Потяните оранжевые линии по краям волны, чтобы активировать обрезку."
        )
        self.btn_apply_trim.clicked.connect(self._apply_waveform_trim)
        right_col.addWidget(self.btn_apply_trim)

        self.btn_save_as = QPushButton(app_icon("download"), "Скачать файл...")
        self.btn_save_as.setEnabled(False)
        self.btn_save_as.setVisible(False)
        self.btn_save_as.setToolTip("Сохранить текущий аудиофайл из плеера в любую папку на компьютере.")
        self.btn_save_as.clicked.connect(self._save_current_file_as)
        right_col.addWidget(self.btn_save_as)

        self.btn_open_outputs = QPushButton(app_icon("folder_open"), "Папка")
        self.btn_open_outputs.setToolTip(f"Открыть папку со всеми готовыми озвучками ({OUTPUTS_DIR}).")
        self.btn_open_outputs.clicked.connect(lambda: open_folder_in_explorer(OUTPUTS_DIR))
        right_col.addWidget(self.btn_open_outputs)

        vol_lbl = QLabel()
        vol_lbl.setPixmap(app_icon("speaker", "#8d97a5", 16).pixmap(16, 16))
        right_col.addWidget(vol_lbl)

        self.vol_slider = QSlider(Qt.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(100)
        self.vol_slider.setFixedWidth(80)
        self.vol_slider.setToolTip("Громкость плеера")
        self.vol_slider.valueChanged.connect(lambda v: self.audio_ctrl.audio_output.setVolume(v / 100.0))
        right_col.addWidget(self.vol_slider)

        self.btn_collapse_player = QPushButton("▾")
        self.btn_collapse_player.setFixedWidth(28)
        self.btn_collapse_player.setToolTip("Свернуть нижний плеер")
        self.btn_collapse_player.clicked.connect(lambda: self._set_collapsed(True))
        right_col.addWidget(self.btn_collapse_player)

        layout.addLayout(right_col)
        root_layout.addWidget(self._expanded_widget)

        self._set_collapsed(True)

    def _set_collapsed(self, collapsed: bool) -> None:
        self._is_collapsed = bool(collapsed)
        has_file = self.current_file is not None and self.current_file.exists()
        self._expanded_widget.setVisible(not self._is_collapsed)
        self._collapsed_widget.setVisible(self._is_collapsed)
        self.btn_expand_player.setVisible(self._is_collapsed and has_file)
        if has_file and self.current_file is not None:
            title = self.lbl_track.text() or self.current_file.name
            self.lbl_collapsed_status.setText(f"Плеер свёрнут — {title}")
        else:
            self.lbl_collapsed_status.setText("Плеер свёрнут — аудиофайл не загружен")

    def is_collapsed(self) -> bool:
        return self._is_collapsed

    def set_loaded_file(self, file_path: Path, display_title: str = "") -> None:
        path = Path(file_path)
        if not path.exists():
            self.clear_loaded_file()
            return
        self.current_file = path
        dur = self.waveform.load_file(self.current_file)
        title = display_title or self.current_file.name
        self.lbl_track.setText(title)
        self.lbl_track.setToolTip(str(self.current_file))
        self.lbl_time.setText(f"00:00 / {int(dur) // 60:02d}:{int(dur) % 60:02d}")
        self.btn_save_as.setEnabled(True)
        self.btn_save_as.setVisible(True)
        self.btn_apply_trim.setEnabled(False)
        self.btn_apply_trim.setVisible(False)
        self._set_collapsed(False)

    def clear_loaded_file(self) -> None:
        self.current_file = None
        self.lbl_track.setText("Аудиофайл не выбран")
        self.lbl_track.setToolTip("")
        self.lbl_time.setText("00:00 / 00:00")
        self.btn_save_as.setEnabled(False)
        self.btn_save_as.setVisible(False)
        self.btn_apply_trim.setEnabled(False)
        self.btn_apply_trim.setVisible(False)
        if hasattr(self.waveform, "clear"):
            try:
                self.waveform.clear()
            except Exception:
                pass
        self.update_play_state(False)
        self._set_collapsed(True)

    def update_play_state(self, is_playing: bool) -> None:
        if is_playing:
            self.btn_play_pause.setText("Остановить")
            set_btn_icon(self.btn_play_pause, "stop", "#ffffff")
        else:
            self.btn_play_pause.setText("Прослушать")
            set_btn_icon(self.btn_play_pause, "play", "#ffffff")

    def update_position(self, pos_ms: int, dur_ms: int) -> None:
        if dur_ms > 0:
            ratio = pos_ms / float(dur_ms)
            self.waveform.set_playback_ratio(ratio)
            p_s = pos_ms // 1000
            d_s = dur_ms // 1000
            self.lbl_time.setText(f"{p_s // 60:02d}:{p_s % 60:02d} / {d_s // 60:02d}:{d_s % 60:02d}")

    def _on_play_pause_clicked(self) -> None:
        if self.current_file and self.current_file.exists():
            self.audio_ctrl.toggle_play(self.current_file)

    def _on_trim_markers_changed(self, s_ratio: float, e_ratio: float) -> None:
        has_trim = (
            self.current_file is not None
            and self.current_file.exists()
            and self.waveform.has_custom_trim()
        )
        self.btn_apply_trim.setEnabled(has_trim)
        self.btn_apply_trim.setVisible(has_trim)

    def _apply_waveform_trim(self) -> None:
        if not self.current_file or not self.current_file.exists():
            return
        s_r, e_r = self.waveform.get_trim_ratios()
        self.audio_ctrl.stop()
        try:
            cropped_path, new_dur = AudioPreprocessor.crop_audio_file_region(
                self.current_file, s_r, e_r
            )
            self.set_loaded_file(cropped_path, f"{cropped_path.name} (обрезан: {new_dur:.1f}с)")
            self.file_trimmed.emit(str(cropped_path), new_dur)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка обрезки", str(exc))

    def _save_current_file_as(self) -> None:
        if not self.current_file or not self.current_file.exists():
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить аудиофайл",
            self.current_file.name,
            "Audio Files (*.wav *.ogg *.flac *.mp3)",
        )
        if save_path:
            safe_copy_file(self.current_file, Path(save_path))
            QMessageBox.information(self, "Сохранено", f"Файл сохранён:\n{save_path}")
