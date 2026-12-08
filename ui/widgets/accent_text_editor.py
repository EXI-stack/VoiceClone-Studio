from bisect import bisect_left
from typing import List, Optional
from PySide6.QtCore import QMimeData, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QMouseEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QWidget

from core.text_processor import (
    AccentPreviewData,
    _INLINE_BRACKET_TAG_RE,
    build_accent_preview_data,
    find_stress_plus_positions,
    has_stress_marks,
    strip_stress_marks,
)


class AccentSyntaxHighlighter(QSyntaxHighlighter):
    """Быстрая блочная подсветка ударений для QPlainTextEdit (O(log N + k) на строку).

    • В режиме PREVIEW подсвечивает ударные гласные в ВЕРХНЕМ РЕГИСТРЕ (голубой + bold),
      а изначально заглавные ударные (+Утро, +Анна, СШ+А) дополнительно выделяет
      подчёркиванием и лёгким фоновым оттенком, чтобы ударение никогда не терялось.
    • В режиме EDIT мягко подсвечивает знаки '+' перед русскими гласными и теги [Роль].
    """

    def __init__(self, document: QTextDocument):
        super().__init__(document)
        self._preview_mode: bool = False
        self._stress_offsets: List[int] = []
        self._stress_is_cap: List[bool] = []
        self._bracket_starts: List[int] = []
        self._bracket_ends: List[int] = []

        self._fmt_stress_lower = QTextCharFormat()
        self._fmt_stress_lower.setForeground(QColor("#60a5fa"))
        self._fmt_stress_lower.setFontWeight(QFont.Weight.Bold)

        self._fmt_stress_upper = QTextCharFormat()
        self._fmt_stress_upper.setForeground(QColor("#60a5fa"))
        self._fmt_stress_upper.setFontWeight(QFont.Weight.Bold)
        self._fmt_stress_upper.setFontUnderline(True)
        self._fmt_stress_upper.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
        self._fmt_stress_upper.setUnderlineColor(QColor("#60a5fa"))
        self._fmt_stress_upper.setBackground(QColor(96, 165, 250, 38))

        self._fmt_tag = QTextCharFormat()
        self._fmt_tag.setForeground(QColor("#a78bfa"))
        self._fmt_tag.setFontWeight(QFont.Weight.DemiBold)

        self._fmt_edit_plus = QTextCharFormat()
        self._fmt_edit_plus.setForeground(QColor("#60a5fa"))
        self._fmt_edit_plus.setFontWeight(QFont.Weight.Bold)

        self._fmt_edit_vowel = QTextCharFormat()
        self._fmt_edit_vowel.setForeground(QColor("#93c5fd"))

    def configure_preview(self, enabled: bool, data: Optional[AccentPreviewData]) -> None:
        self._preview_mode = enabled
        if enabled and data is not None:
            self._stress_offsets = [pos for pos, _ in data.stress_positions_in_preview]
            self._stress_is_cap = [is_cap for _, is_cap in data.stress_positions_in_preview]
            self._bracket_starts = [s for s, _ in data.bracket_spans_in_preview]
            self._bracket_ends = [e for _, e in data.bracket_spans_in_preview]
        else:
            self._stress_offsets = []
            self._stress_is_cap = []
            self._bracket_starts = []
            self._bracket_ends = []

    def highlightBlock(self, text: str) -> None:
        if not text:
            return

        if self._preview_mode:
            block_start = self.currentBlock().position()
            block_end = block_start + len(text)

            if self._bracket_ends:
                b_idx = bisect_left(self._bracket_ends, block_start + 1)
                n_b = len(self._bracket_starts)
                while b_idx < n_b and self._bracket_starts[b_idx] < block_end:
                    s = max(self._bracket_starts[b_idx], block_start)
                    e = min(self._bracket_ends[b_idx], block_end)
                    if e > s:
                        self.setFormat(s - block_start, e - s, self._fmt_tag)
                    b_idx += 1

            if self._stress_offsets:
                s_idx = bisect_left(self._stress_offsets, block_start)
                n_s = len(self._stress_offsets)
                while s_idx < n_s:
                    pos = self._stress_offsets[s_idx]
                    if pos >= block_end:
                        break
                    fmt = self._fmt_stress_upper if self._stress_is_cap[s_idx] else self._fmt_stress_lower
                    self.setFormat(pos - block_start, 1, fmt)
                    s_idx += 1
        else:
            if "[" in text:
                for m in _INLINE_BRACKET_TAG_RE.finditer(text):
                    self.setFormat(m.start(), m.end() - m.start(), self._fmt_tag)

            if "+" in text:
                for pos in find_stress_plus_positions(text):
                    self.setFormat(pos, 1, self._fmt_edit_plus)
                    if pos + 1 < len(text):
                        self.setFormat(pos + 1, 1, self._fmt_edit_vowel)


class AccentTextEditor(QPlainTextEdit):
    """Двухслойный редактор текста с визуальным режимом ударений (Smart Accent View).

    Единый источник истины — `self._raw_text` (всегда хранит исходный текст с '+').
    • В режиме EDIT пользователь редактирует сырой текст с плюсами.
    • В режиме PREVIEW (Read-Only) отображается текст без '+' с ударными гласными
      в ВЕРХНЕМ РЕГИСТРЕ и цветовой подсветкой; для синтеза всегда отдаётся `_raw_text`.
    """

    raw_text_changed = Signal()
    preview_mode_changed = Signal(bool)
    accents_availability_changed = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._raw_text: str = ""
        self._preview_mode: bool = False
        self._has_accents: bool = False
        self._internal_update: bool = False
        self._preview_data: Optional[AccentPreviewData] = None

        self._highlighter = AccentSyntaxHighlighter(self.document())
        self.setProperty("previewMode", "false")
        self.textChanged.connect(self._on_qt_text_changed)

    @staticmethod
    def _normalize_newlines(text: str) -> str:
        if "\r" in text:
            return text.replace("\r\n", "\n").replace("\r", "\n")
        return text

    def get_raw_text(self) -> str:
        """Возвращает канонический текст с плюсами (+) для нейросетей и статистики."""
        if not self._preview_mode and not self._internal_update:
            self._raw_text = self._normalize_newlines(self.toPlainText())
        return self._raw_text

    def is_preview_mode(self) -> bool:
        return self._preview_mode

    def has_accents(self) -> bool:
        return self._has_accents

    def _update_has_accents(self) -> None:
        new_has = has_stress_marks(self._raw_text)
        if new_has != self._has_accents:
            self._has_accents = new_has
            self.accents_availability_changed.emit(new_has)

    def _apply_preview_style_property(self, enabled: bool) -> None:
        self.setProperty("previewMode", "true" if enabled else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.viewport().update()

    def _capture_scroll_state(self) -> tuple:
        vbar = self.verticalScrollBar()
        hbar = self.horizontalScrollBar()
        old_val = vbar.value()
        old_max = vbar.maximum()
        ratio = (old_val / old_max) if old_max > 0 else 0.0
        return old_val, old_max, ratio, hbar.value()

    def _restore_scroll_state(
        self,
        scroll_state: tuple,
        ensure_cursor_if_offscreen: bool = False,
    ) -> None:
        old_val, old_max, ratio, h_val = scroll_state

        def _apply() -> None:
            vbar = self.verticalScrollBar()
            hbar = self.horizontalScrollBar()
            new_max = vbar.maximum()
            if old_max > 0 and new_max > 0:
                target_v = int(round(ratio * new_max))
                vbar.setValue(max(0, min(new_max, target_v)))
            else:
                vbar.setValue(max(0, min(new_max, old_val)))
            hbar.setValue(max(0, min(hbar.maximum(), h_val)))
            if ensure_cursor_if_offscreen:
                self.ensureCursorVisible()

        _apply()
        QTimer.singleShot(0, _apply)

    def _set_cursor_indices(self, anchor_pos: int, caret_pos: int) -> None:
        doc_len = max(0, self.document().characterCount() - 1)
        anchor_clamped = max(0, min(doc_len, anchor_pos))
        caret_clamped = max(0, min(doc_len, caret_pos))
        cursor = self.textCursor()
        cursor.setPosition(anchor_clamped)
        if caret_clamped != anchor_clamped:
            cursor.setPosition(caret_clamped, QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)

    def _on_qt_text_changed(self) -> None:
        if self._internal_update or self._preview_mode:
            return
        self._raw_text = self._normalize_newlines(self.toPlainText())
        self._preview_data = None
        self._update_has_accents()
        self.raw_text_changed.emit()

    def set_raw_text(
        self,
        text: str,
        preview_mode: Optional[bool] = None,
        preserve_scroll: bool = False,
    ) -> None:
        """Программная установка канонического текста (например, при открытии .TXT/.MD)."""
        normalized = self._normalize_newlines(text or "")
        scroll_state = self._capture_scroll_state() if preserve_scroll else (0, 0, 0.0, 0)

        self._raw_text = normalized
        self._preview_data = None
        self._update_has_accents()

        target_preview = self._preview_mode if preview_mode is None else bool(preview_mode)
        if target_preview and not self._has_accents:
            target_preview = False

        mode_changed = (target_preview != self._preview_mode)
        self._preview_mode = target_preview

        self._internal_update = True
        try:
            self.setReadOnly(target_preview)
            self._apply_preview_style_property(target_preview)
            if target_preview:
                self._preview_data = build_accent_preview_data(self._raw_text)
                self._highlighter.configure_preview(True, self._preview_data)
                self.setPlainText(self._preview_data.preview_text)
            else:
                self._highlighter.configure_preview(False, None)
                self.setPlainText(self._raw_text)
        finally:
            self._internal_update = False

        if preserve_scroll:
            self._restore_scroll_state(scroll_state)

        self.raw_text_changed.emit()
        if mode_changed:
            self.preview_mode_changed.emit(self._preview_mode)

    def apply_accented_text(self, accented_text: str, enter_preview: bool = True) -> None:
        """Применяет результат AccentPreviewWorker с сохранением позиции скролла."""
        self.set_raw_text(accented_text, preview_mode=enter_preview, preserve_scroll=True)

    def set_preview_mode(
        self,
        enabled: bool,
        target_preview_cursor: Optional[int] = None,
    ) -> None:
        """Переключает редактор между режимами EDIT (сырой '+') и PREVIEW (КАПС + подсветка)
        с сохранением позиции скролла и точным переносом позиции курсора."""
        desired = bool(enabled)
        if not self._preview_mode:
            self._raw_text = self._normalize_newlines(self.toPlainText())
            self._update_has_accents()

        if desired and not self._has_accents:
            desired = False

        if desired == self._preview_mode:
            return

        scroll_state = self._capture_scroll_state()
        cur = self.textCursor()
        old_anchor = cur.anchor()
        old_pos = cur.position()

        if desired:
            data = build_accent_preview_data(self._raw_text)
            self._preview_data = data
            r2p = data.raw_to_preview
            new_anchor = r2p[min(old_anchor, len(r2p) - 1)] if r2p else 0
            new_pos = r2p[min(old_pos, len(r2p) - 1)] if r2p else 0
            target_text = data.preview_text
        else:
            data = self._preview_data or build_accent_preview_data(self._raw_text)
            p2r = data.preview_to_raw
            if target_preview_cursor is not None:
                clamped = max(0, min(target_preview_cursor, len(p2r) - 1)) if p2r else 0
                mapped = p2r[clamped] if p2r else 0
                new_anchor = mapped
                new_pos = mapped
            else:
                new_anchor = p2r[min(old_anchor, len(p2r) - 1)] if p2r else 0
                new_pos = p2r[min(old_pos, len(p2r) - 1)] if p2r else 0
            self._preview_data = None
            target_text = self._raw_text

        self._preview_mode = desired
        self._internal_update = True
        try:
            self.setReadOnly(desired)
            self._apply_preview_style_property(desired)
            self._highlighter.configure_preview(desired, self._preview_data if desired else None)
            self.setPlainText(target_text)
            self._set_cursor_indices(new_anchor, new_pos)
        finally:
            self._internal_update = False

        self._restore_scroll_state(
            scroll_state,
            ensure_cursor_if_offscreen=(target_preview_cursor is not None),
        )
        self.preview_mode_changed.emit(self._preview_mode)

    def toggle_preview_mode(self) -> None:
        if self._preview_mode:
            self.set_preview_mode(False)
            self.setFocus()
        elif self._has_accents:
            self.set_preview_mode(True)

    def insert_accent_plus(self) -> bool:
        if self._preview_mode:
            return False
        cursor = self.textCursor()
        cursor.insertText("+")
        self.setFocus()
        return True

    def _get_selected_text_variant(self, keep_plus: bool) -> str:
        cur = self.textCursor()
        if not self._preview_mode:
            raw_full = self.get_raw_text()
            if not cur.hasSelection():
                return raw_full if keep_plus else strip_stress_marks(raw_full)
            s, e = cur.selectionStart(), cur.selectionEnd()
            if keep_plus:
                return raw_full[s:e]
            data = build_accent_preview_data(raw_full)
            ps = data.raw_to_preview[max(0, min(s, len(data.raw_to_preview) - 1))]
            pe = data.raw_to_preview[max(0, min(e, len(data.raw_to_preview) - 1))]
            return data.clean_text[ps:pe]

        data = self._preview_data or build_accent_preview_data(self._raw_text)
        if not cur.hasSelection():
            return self._raw_text if keep_plus else data.clean_text

        sel_start = cur.selectionStart()
        sel_end = cur.selectionEnd()
        if not keep_plus:
            return data.clean_text[sel_start:sel_end]

        p2r = data.preview_to_raw
        if not p2r:
            return ""
        raw_start = p2r[max(0, min(sel_start, len(p2r) - 1))]
        raw_end = p2r[max(0, min(sel_end, len(p2r) - 1))]
        return self._raw_text[raw_start:raw_end]

    def createMimeDataFromSelection(self) -> QMimeData:
        """При Ctrl+C в режиме PREVIEW копирует чистый текст без искусственного КАПСА и без '+'."""
        if not self._preview_mode:
            return super().createMimeDataFromSelection()
        mime = QMimeData()
        mime.setText(self._get_selected_text_variant(keep_plus=False))
        return mime

    def _copy_to_clipboard(self, keep_plus: bool) -> None:
        text_out = self._get_selected_text_variant(keep_plus=keep_plus)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text_out)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Двойной клик в режиме PREVIEW сразу переводит в режим редактирования на том же слове."""
        if self._preview_mode and event.button() == Qt.MouseButton.LeftButton:
            pos_pt = event.position().toPoint() if hasattr(event, "position") else event.pos()
            preview_pos = self.cursorForPosition(pos_pt).position()
            self.set_preview_mode(False, target_preview_cursor=preview_pos)
            self.setFocus()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        menu = self.createStandardContextMenu()
        first_action = menu.actions()[0] if menu.actions() else None

        if self._preview_mode:
            click_pos = self.cursorForPosition(event.pos()).position()

            act_edit = menu.addAction("Редактировать ударения (+)   Ctrl+E")
            act_edit.triggered.connect(
                lambda checked=False, p=click_pos: (
                    self.set_preview_mode(False, target_preview_cursor=p),
                    self.setFocus(),
                )
            )
            act_copy_clean = menu.addAction("Копировать чистый текст")
            act_copy_clean.triggered.connect(lambda checked=False: self._copy_to_clipboard(False))

            act_copy_plus = menu.addAction("Копировать с ударениями (+)")
            act_copy_plus.triggered.connect(lambda checked=False: self._copy_to_clipboard(True))

            if first_action is not None:
                menu.insertAction(first_action, act_edit)
                menu.insertAction(first_action, act_copy_clean)
                menu.insertAction(first_action, act_copy_plus)
                menu.insertSeparator(first_action)
        elif self._has_accents:
            act_preview = menu.addAction("Сохранить и показать КАПС   Ctrl+S")
            act_preview.triggered.connect(lambda checked=False: self.set_preview_mode(True))
            if first_action is not None:
                menu.insertAction(first_action, act_preview)
                menu.insertSeparator(first_action)

        menu.exec(event.globalPos())
