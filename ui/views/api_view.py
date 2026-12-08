from typing import Optional
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from api_server import BackgroundAPIServer
from ui.icons import set_btn_icon


class APIView(QWidget):
    def __init__(self, api_server: BackgroundAPIServer, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.api_server = api_server
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        api_box = QGroupBox("Управление локальным сервером VoiceClone API (OpenAI TTS совместимый)")
        api_layout = QVBoxLayout(api_box)

        ctrl_row = QHBoxLayout()
        self.lbl_api_status = QLabel("Статус сервера: Остановлен (http://127.0.0.1:8010)")
        self.btn_toggle_api = QPushButton("Запустить API-сервер")
        self.btn_toggle_api.setObjectName("primaryBtn")
        set_btn_icon(self.btn_toggle_api, "plug", "#ffffff")
        self.btn_toggle_api.clicked.connect(self._toggle_api_server)
        ctrl_row.addWidget(self.lbl_api_status, 1)
        ctrl_row.addWidget(self.btn_toggle_api)
        api_layout.addLayout(ctrl_row)

        guide = QPlainTextEdit()
        guide.setReadOnly(True)
        guide.setPlainText(
            "Когда API-сервер запущен, доступны локальные эндпоинты:\n"
            "POST http://127.0.0.1:8010/v1/audio/speech\n"
            "GET  http://127.0.0.1:8010/v1/voices\n\n"
            "Пример вызова из Python:\n"
            "------------------------------------------------------------------------\n"
            "import requests\n\n"
            "response = requests.post(\n"
            "    'http://127.0.0.1:8010/v1/audio/speech',\n"
            "    json={'input': 'Привет из LM Studio!', 'voice': 'Мой Голос', 'speed': 1.0}\n"
            ")\n"
            "open('reply.wav', 'wb').write(response.content)\n"
        )
        api_layout.addWidget(guide)
        layout.addWidget(api_box)

    def _toggle_api_server(self) -> None:
        if not self.api_server.is_running:
            self.api_server.start()
            self.lbl_api_status.setText("Статус сервера: ● АКТИВЕН (http://127.0.0.1:8010/v1/audio/speech)")
            self.lbl_api_status.setStyleSheet("color: #2fbf8f; font-weight: bold;")
            self.btn_toggle_api.setText("Остановить API-сервер")
            set_btn_icon(self.btn_toggle_api, "stop", "#ffffff")
        else:
            self.api_server.stop()
            self.lbl_api_status.setText("Статус сервера: Остановлен")
            self.lbl_api_status.setStyleSheet("color: #8d97a5;")
            self.btn_toggle_api.setText("Запустить API-сервер")
            set_btn_icon(self.btn_toggle_api, "plug", "#ffffff")