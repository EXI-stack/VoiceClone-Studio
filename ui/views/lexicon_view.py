import json
from pathlib import Path
from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from database import DatabaseManager
from ui.icons import app_icon


class LexiconView(QWidget):

    def __init__(self, db: DatabaseManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.db = db
        self._build_ui()
        self.refresh_table()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        add_box = QGroupBox("Добавить новое правило произношения или ударения (+ перед ударной гласной)")
        add_layout = QHBoxLayout(add_box)

        add_layout.addWidget(QLabel("Слово в тексте:"))
        self.input_word = QLineEdit()
        self.input_word.setPlaceholderText("Например: Arasaka или замком")
        add_layout.addWidget(self.input_word, 1)

        add_layout.addWidget(QLabel("Как произносить:"))
        self.input_repl = QLineEdit()
        self.input_repl.setPlaceholderText("Например: Арас+ака или з+амком")
        add_layout.addWidget(self.input_repl, 1)

        add_layout.addWidget(QLabel("Категория / Игра:"))
        self.input_cat = QLineEdit("Общий")
        add_layout.addWidget(self.input_cat)

        self.chk_case = QCheckBox("Учитывать регистр")
        add_layout.addWidget(self.chk_case)

        self.btn_add = QPushButton(app_icon("plus", "#ffffff"), "Добавить в словарь")
        self.btn_add.setObjectName("primaryBtn")
        self.btn_add.clicked.connect(self._add_rule)
        add_layout.addWidget(self.btn_add)
        layout.addWidget(add_box)

        table_box = QGroupBox("Активные правила словаря ударений и лора")
        t_layout = QVBoxLayout(table_box)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Исходное слово", "Произношение (с ударением +)", "Категория / Игра", "Регистр", "Удалить"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        t_layout.addWidget(self.table, 1)

        bottom_row = QHBoxLayout()
        btn_export = QPushButton(app_icon("box"), "Экспортировать словарь (.JSON)")
        btn_export.clicked.connect(self._export_json)
        btn_import = QPushButton(app_icon("download"), "Импортировать словарь (.JSON)")
        btn_import.clicked.connect(self._import_json)
        bottom_row.addWidget(btn_export)
        bottom_row.addWidget(btn_import)
        bottom_row.addStretch()
        t_layout.addLayout(bottom_row)

        layout.addWidget(table_box, 1)

    def refresh_table(self) -> None:
        rules = self.db.get_pronunciation_rules(only_enabled=False)
        self.table.setRowCount(len(rules))
        for row, r in enumerate(rules):
            w_item = QTableWidgetItem(r["word_pattern"])
            w_item.setFlags(w_item.flags() & ~Qt.ItemIsEditable)
            r_item = QTableWidgetItem(r["replacement_text"])
            r_item.setFlags(r_item.flags() & ~Qt.ItemIsEditable)
            c_item = QTableWidgetItem(r.get("category", "Общий"))
            c_item.setFlags(c_item.flags() & ~Qt.ItemIsEditable)
            cs_item = QTableWidgetItem("Да" if r.get("case_sensitive") else "Нет")
            cs_item.setFlags(cs_item.flags() & ~Qt.ItemIsEditable)

            self.table.setItem(row, 0, w_item)
            self.table.setItem(row, 1, r_item)
            self.table.setItem(row, 2, c_item)
            self.table.setItem(row, 3, cs_item)

            btn_del = QPushButton(app_icon("trash", "#f1949b"), "")
            btn_del.setObjectName("dangerBtn")
            btn_del.setToolTip("Удалить правило")
            btn_del.clicked.connect(lambda checked=False, rid=r["id"]: self._delete_rule(rid))
            self.table.setCellWidget(row, 4, btn_del)

    def _add_rule(self) -> None:
        w = self.input_word.text().strip()
        repl = self.input_repl.text().strip()
        if not w or not repl:
            return
        self.db.add_pronunciation_rule(
            word_pattern=w,
            replacement_text=repl,
            case_sensitive=self.chk_case.isChecked(),
            category=self.input_cat.text().strip() or "Общий",
        )
        self.input_word.clear()
        self.input_repl.clear()
        self.refresh_table()

    def _delete_rule(self, rule_id: int) -> None:
        self.db.delete_pronunciation_rule(rule_id)
        self.refresh_table()

    def _export_json(self) -> None:
        save_p, _ = QFileDialog.getSaveFileName(self, "Экспортировать словарь", "lore_lexicon.json", "JSON (*.json)")
        if not save_p:
            return
        rules = self.db.get_pronunciation_rules()
        Path(save_p).write_text(json.dumps(rules, indent=2, ensure_ascii=False), encoding="utf-8")
        QMessageBox.information(self, "Экспорт", f"Словарь сохранён ({len(rules)} правил):\n{save_p}")

    def _import_json(self) -> None:
        open_p, _ = QFileDialog.getOpenFileName(self, "Импортировать словарь", "", "JSON (*.json)")
        if not open_p:
            return
        try:
            data = json.loads(Path(open_p).read_text(encoding="utf-8"))
            count = 0
            for item in data:
                if isinstance(item, dict) and item.get("word_pattern") and item.get("replacement_text"):
                    self.db.add_pronunciation_rule(
                        word_pattern=item["word_pattern"],
                        replacement_text=item["replacement_text"],
                        case_sensitive=bool(item.get("case_sensitive", False)),
                        category=item.get("category", "Импорт"),
                    )
                    count += 1
            self.refresh_table()
            QMessageBox.information(self, "Импорт", f"Импортировано правил: {count} шт.")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка импорта", str(exc))