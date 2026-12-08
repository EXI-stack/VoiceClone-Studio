from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from database import DatabaseManager
from ui.icons import app_icon

try:
    from ui.dialogs.error_dialog import ErrorReportDialog
except ImportError:
    ErrorReportDialog = None  # type: ignore


class JobQueueDialog(QDialog):

    play_requested = Signal(str)
    cancel_active_requested = Signal()
    tasks_changed = Signal()

    def __init__(self, db: DatabaseManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.db = db
        self.system_tasks: Dict[str, Dict[str, Any]] = {}
        self._sys_counter = 0
        self.setWindowTitle("Диспетчер фоновых задач (Озвучка, Датасет, Обучение, Модели)")
        self.resize(900, 470)
        self._build_ui()
        self.refresh_table()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        lbl = QLabel(
            "Все задачи выполняются в фоновом режиме — здесь видны нарезка датасетов, распознавание, обучение и синтез."
        )
        lbl.setStyleSheet("color: #94a3b8;")
        top_row.addWidget(lbl, 1)

        self.btn_cancel_current = QPushButton(app_icon("stop", "#f1949b"), "Остановить текущую задачу")
        self.btn_cancel_current.setObjectName("dangerBtn")
        self.btn_cancel_current.clicked.connect(self._cancel_all_active)
        top_row.addWidget(self.btn_cancel_current)

        self.btn_clear_done = QPushButton(app_icon("broom"), "Очистить завершённые")
        self.btn_clear_done.clicked.connect(self._clear_done)
        top_row.addWidget(self.btn_clear_done)
        layout.addLayout(top_row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "Задача", "Статус", "Прогресс / Детали", "Действие"])
        self.table.horizontalHeader().setFixedHeight(34)
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        layout.addWidget(self.table)

    def start_system_task(
        self,
        task_key: str,
        title: str,
        cancel_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self._sys_counter += 1
        self.system_tasks[task_key] = {
            "id": f"S{self._sys_counter}",
            "title": title,
            "status": "running",
            "progress_pct": 0,
            "status_message": "Запуск процесса...",
            "error_log": "",
            "output_path": "",
            "cancel_fn": cancel_fn,
        }
        self.refresh_table()
        self.tasks_changed.emit()

    def update_system_task(self, task_key: str, pct: int, message: str) -> None:
        if task_key not in self.system_tasks:
            self.start_system_task(task_key, task_key)
        t = self.system_tasks[task_key]
        t["status"] = "running"
        t["progress_pct"] = max(0, min(100, int(pct)))
        t["status_message"] = message
        if self.isVisible():
            self.refresh_table()
        self.tasks_changed.emit()

    def finish_system_task(
        self,
        task_key: str,
        success: bool,
        message: str,
        cancelled: bool = False,
        output_path: str = "",
        error_log: str = "",
    ) -> None:
        if task_key not in self.system_tasks:
            return
        t = self.system_tasks[task_key]
        t["status"] = "cancelled" if cancelled else ("completed" if success else "failed")
        t["progress_pct"] = 100 if success else t.get("progress_pct", 0)
        t["status_message"] = message
        t["error_log"] = error_log or ("" if success else message)
        t["output_path"] = output_path
        t["cancel_fn"] = None
        self.refresh_table()
        self.tasks_changed.emit()

    def active_count(self) -> int:
        sys_active = sum(1 for t in self.system_tasks.values() if t.get("status") in ("pending", "running"))
        db_jobs = self.db.get_queue_jobs(limit=30)
        db_active = sum(1 for j in db_jobs if j.get("status") in ("pending", "running"))
        return sys_active + db_active

    def _cancel_all_active(self) -> None:
        for t in self.system_tasks.values():
            if t.get("status") == "running" and callable(t.get("cancel_fn")):
                try:
                    t["cancel_fn"]()
                except Exception:
                    pass
        self.cancel_active_requested.emit()

    def _show_task_error_log(self, title: str, summary: str, full_log: str) -> None:
        log_text = full_log or summary
        if ErrorReportDialog is not None:
            dlg = ErrorReportDialog(title, summary, log_text, self)
            dlg.exec()
        else:
            QMessageBox.critical(self, title, f"{summary}\n\n{log_text}")

    def refresh_table(self) -> None:
        sys_list: List[Dict[str, Any]] = list(reversed(list(self.system_tasks.values())))
        db_jobs = self.db.get_queue_jobs(limit=50)
        all_rows = sys_list + db_jobs

        self.table.setRowCount(len(all_rows))
        status_badges = {
            "pending": "В очереди",
            "running": "● Выполняется",
            "completed": "Готово",
            "cancelled": "Остановлено",
            "failed": "Ошибка",
        }
        status_colors = {
            "pending": "#8d97a5",
            "running": "#4c8dff",
            "completed": "#2fbf8f",
            "cancelled": "#f0a13c",
            "failed": "#f06a7a",
        }
        for row, j in enumerate(all_rows):
            raw_id = str(j.get("id", ""))
            id_str = raw_id if raw_id.startswith("S") else f"#{raw_id}"
            id_item = QTableWidgetItem(id_str)
            id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)

            title_str = j.get("title", "")
            title_item = QTableWidgetItem(title_str)
            title_item.setFlags(title_item.flags() & ~Qt.ItemIsEditable)

            st_raw = j.get("status", "pending")
            st_item = QTableWidgetItem(status_badges.get(st_raw, st_raw))
            st_item.setFlags(st_item.flags() & ~Qt.ItemIsEditable)
            if st_raw in status_colors:
                st_item.setForeground(QColor(status_colors[st_raw]))

            status_msg = j.get("status_message", "")
            msg_item = QTableWidgetItem(f"[{j.get('progress_pct', 0)}%] {status_msg}")
            msg_item.setFlags(msg_item.flags() & ~Qt.ItemIsEditable)

            self.table.setItem(row, 0, id_item)
            self.table.setItem(row, 1, title_item)
            self.table.setItem(row, 2, st_item)
            self.table.setItem(row, 3, msg_item)

            out_p = j.get("output_path", "")
            cancel_fn = j.get("cancel_fn")
            err_log = j.get("error_log", "")

            if st_raw == "running" and callable(cancel_fn):
                btn_stop = QPushButton(app_icon("stop", "#f1949b"), "Стоп")
                btn_stop.setObjectName("dangerBtn")
                btn_stop.clicked.connect(lambda checked=False, fn=cancel_fn: fn())
                self.table.setCellWidget(row, 4, btn_stop)
            elif out_p and Path(out_p).exists():
                btn_play = QPushButton(app_icon("play"), "Слушать")
                btn_play.clicked.connect(lambda checked=False, p=out_p: self.play_requested.emit(p))
                self.table.setCellWidget(row, 4, btn_play)
            elif st_raw == "failed" or err_log:
                btn_err = QPushButton(app_icon("search", "#f1949b"), "Лог ошибки")
                btn_err.setObjectName("dangerBtn")
                btn_err.setToolTip("Посмотреть подробную сводку и скопировать полный стек ошибки.")
                btn_err.clicked.connect(
                    lambda checked=False, t=title_str, s=status_msg, l=err_log: self._show_task_error_log(
                        f"Ошибка задачи: {t}", s, l
                    )
                )
                self.table.setCellWidget(row, 4, btn_err)
            else:
                self.table.setItem(row, 4, QTableWidgetItem("—"))

    def _clear_done(self) -> None:
        self.system_tasks = {
            k: v for k, v in self.system_tasks.items() if v.get("status") in ("pending", "running")
        }
        self.db.clear_finished_jobs()
        self.refresh_table()
        self.tasks_changed.emit()