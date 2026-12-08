from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ui.icons import set_btn_icon


class CollapsibleBox(QWidget):
    def __init__(self, title: str = "Расширенные настройки", expanded: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._expanded = expanded

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 2, 0, 2)
        self.main_layout.setSpacing(6)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.toggle_btn.setMinimumHeight(36)
        self.toggle_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #141a23;
                border: 1px solid #242e3b;
                border-left: 3px solid #4c8dff;
                border-radius: 8px;
                padding: 7px 14px;
                text-align: left;
                color: #c6cdd8;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1a212c;
                border-color: #4c8dff;
                color: #ffffff;
            }
            """
        )
        self.toggle_btn.clicked.connect(self.toggle)
        self.main_layout.addWidget(self.toggle_btn)

        self.content_frame = QFrame()
        self.content_frame.setObjectName("collapsibleContent")
        self.content_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.content_frame.setStyleSheet(
            "QFrame#collapsibleContent { background-color: #12161d; border: 1px solid #1f2833; border-radius: 9px; }"
        )
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(12, 12, 12, 12)
        self.content_layout.setSpacing(8)
        self.main_layout.addWidget(self.content_frame)

        self._update_state()

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._update_state()

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self._update_state()

    def _on_toggled(self, expanded: bool) -> None:
        self.set_expanded(expanded)

    def _update_state(self) -> None:
        set_btn_icon(self.toggle_btn, "chevron_down" if self._expanded else "chevron_right")
        hint = "(нажмите, чтобы свернуть)" if self._expanded else "(нажмите, чтобы открыть детальные параметры)"
        self.toggle_btn.setText(f"{self._title}   {hint}")
        self.content_frame.setVisible(self._expanded)