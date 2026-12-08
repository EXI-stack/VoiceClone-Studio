from pathlib import Path
from typing import List, Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from ui.icons import app_icon


class TakeSelectorWidget(QWidget):

    play_take_requested = Signal(str)
    favorite_take_selected = Signal(int, str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._takes: List[str] = []
        self._selected_idx: int = 0

        self.layout_row = QHBoxLayout(self)
        self.layout_row.setContentsMargins(0, 0, 0, 0)
        self.layout_row.setSpacing(6)

        self.lbl_info = QLabel("Дубли:")
        self.lbl_info.setStyleSheet("color: #94a3b8; font-weight: 600;")
        self.layout_row.addWidget(self.lbl_info)

        self.buttons_container = QWidget()
        self.btns_layout = QHBoxLayout(self.buttons_container)
        self.btns_layout.setContentsMargins(0, 0, 0, 0)
        self.btns_layout.setSpacing(6)
        self.layout_row.addWidget(self.buttons_container)
        self.layout_row.addStretch()

        self.setVisible(False)

    def set_takes(self, takes_paths: List[str], selected_idx: int = 0) -> None:
        self._takes = [str(p) for p in takes_paths if p and Path(p).exists()]
        self._selected_idx = max(0, min(selected_idx, max(0, len(self._takes) - 1)))

        while self.btns_layout.count():
            item = self.btns_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if len(self._takes) <= 1:
            self.setVisible(False)
            return

        self.setVisible(True)
        for idx, t_path in enumerate(self._takes):
            is_fav = idx == self._selected_idx
            if is_fav:
                btn = QPushButton(app_icon("star", "#ffffff"), f"Дубль {idx + 1}")
            else:
                btn = QPushButton(app_icon("play"), f"Дубль {idx + 1}")
            if is_fav:
                btn.setObjectName("primaryBtn")
            btn.setToolTip(
                f"Клик — прослушать Дубль #{idx + 1} и сделать его основным результатом.\nФайл: {Path(t_path).name}"
            )
            btn.clicked.connect(lambda checked=False, i=idx, p=t_path: self._on_take_clicked(i, p))
            self.btns_layout.addWidget(btn)

    def _on_take_clicked(self, idx: int, path_str: str) -> None:
        self._selected_idx = idx
        self.set_takes(self._takes, selected_idx=idx)
        self.favorite_take_selected.emit(idx, path_str)
        self.play_take_requested.emit(path_str)