"""Compact, keyboard-accessible swatches for the recently used colours."""

from __future__ import annotations

from oklab_colour_picker.domain.color_math import srgb_to_oklab
from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtGui, QtWidgets


class ColourHistoryStrip(QtWidgets.QWidget):
    recalled = QtCore.pyqtSignal(object)
    cleared = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAccessibleName("Recently Used Colours")
        self._colours: tuple[bytes, ...] = ()

        self._clear = QtWidgets.QToolButton(self)
        self._clear.setAutoRaise(True)
        self._clear.setAccessibleName("Clear Colour History")
        self._clear.setToolTip("Clear Colour History")
        self._clear.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogResetButton))
        self._clear.setEnabled(False)
        self._clear.clicked.connect(self.cleared)

        content = QtWidgets.QWidget()
        self._swatches = QtWidgets.QVBoxLayout(content)
        self._swatches.setContentsMargins(0, 0, 0, 0)
        self._swatches.setSpacing(2)
        self._swatches.addStretch()

        self._scroll = QtWidgets.QScrollArea(self)
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(content)
        scrollbar_width = self.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent)
        self._scroll.setFixedWidth(26 + scrollbar_width)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._clear, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._scroll)

    def set_recall_enabled(self, enabled: bool) -> None:
        self._scroll.setEnabled(enabled)

    def show_colours(self, colours: tuple[bytes, ...]) -> None:
        if colours == self._colours:
            return
        for _ in self._colours:
            button = self._swatches.takeAt(0).widget()
            button.hide()
            button.deleteLater()
        self._colours = colours
        for index, rgb in enumerate(colours):
            self._swatches.insertWidget(index, self._make_swatch(rgb))
        self._clear.setEnabled(bool(colours))
        self._scroll.verticalScrollBar().setValue(0)

    def _make_swatch(self, rgb: bytes) -> QtWidgets.QToolButton:
        colour = QtGui.QColor(*rgb)
        patch = QtGui.QPixmap(18, 18)
        patch.fill(colour)
        button = QtWidgets.QToolButton(self)
        button.setIcon(QtGui.QIcon(patch))
        button.setIconSize(patch.size())
        button.setFixedSize(24, 24)
        button.setToolTip(colour.name().upper())
        button.setAccessibleName(f"Use {colour.name().upper()}")
        button.clicked.connect(
            lambda: self.recalled.emit(srgb_to_oklab([channel / 255 for channel in rgb]))
        )
        return button
