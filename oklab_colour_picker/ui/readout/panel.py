"""Readout panel: swatch plus L/C/H gradient sliders."""

from __future__ import annotations

import math

from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtGui, QtWidgets

from oklab_colour_picker.app.readout_presenter import (
    ReadoutDisplay,
    ReadoutPresenter,
)
from oklab_colour_picker.domain import color_math
from oklab_colour_picker.domain.colour_presentation import (
    PresentedColour,
    require_presented_colour,
)
from oklab_colour_picker.domain.colour_state import ColourIntent
from oklab_colour_picker.app.controller import ChangeKind
from oklab_colour_picker.ui.readout.axis import AxisTrackPresenter, ReadoutAxisRows
from oklab_colour_picker.ui.readout.swatch import UnifiedSwatch, hex_to_oklab


class ReadoutPanel(QtWidgets.QWidget):
    """Unified swatch + L/C/H gradient sliders."""

    previewed = QtCore.pyqtSignal(object)
    committed = QtCore.pyqtSignal(object)
    edit_cancelled = QtCore.pyqtSignal()
    revert_requested = QtCore.pyqtSignal()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._editing = False
        # Keep OKLab lightness at full precision across readout edits.
        self._lightness = 0.5
        self._preview_lightness: float | None = None
        self._presenter = ReadoutPresenter()
        self._track_presenter = AxisTrackPresenter()
        self._pending_track_lch: tuple[float, float, float] | None = None
        self._track_timer = QtCore.QTimer(self)
        self._track_timer.setSingleShot(True)
        self._track_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self._track_timer.timeout.connect(self._refresh_pending_tracks)

        self._swatch = UnifiedSwatch(self)
        self._swatch.edit_started.connect(self._begin_edit)
        self._swatch.edit_cancelled.connect(self._cancel_edit)
        self._swatch.hex_committed.connect(self._on_hex_committed)
        self._swatch.revert_clicked.connect(self.revert_requested.emit)

        self._rows = ReadoutAxisRows.create(self)
        self._row_l = self._rows.lightness
        self._row_c = self._rows.chroma
        self._row_h = self._rows.hue

        self._row_l.valueChanged.connect(self._on_l_changed)
        self._row_c.valueChanged.connect(self._on_c_changed)
        self._row_h.valueChanged.connect(self._on_h_changed)
        for row, name in zip(self._rows.as_tuple(), ("Lightness", "Chroma", "Hue")):
            row.spin.setAccessibleName(name)
            row.slider.setAccessibleName(f"{name} slider")
            row.editStarted.connect(self._begin_edit)
            row.editCancelled.connect(self._cancel_edit)

        self._build_layout()
        neutral = (self._lightness, 0.0, 0.0)
        srgb8 = tuple(int(value) for value in color_math.oklab_to_srgb8(neutral))
        self._apply_display(ReadoutDisplay(neutral, srgb8, False, None), sync_axes=True)

    def _build_layout(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._swatch)
        for row in self._rows.as_tuple():
            layout.addWidget(row)

    @property
    def hue_intent(self) -> float:
        return math.radians(self._row_h.value()) % math.tau

    def show_colour(
        self,
        colour: PresentedColour,
        kind: ChangeKind | None = None,
        *,
        previous: ColourIntent | None = None,
    ) -> None:
        require_presented_colour(colour)
        if kind is not ChangeKind.PREVIEW:
            self._editing = False
            self._swatch.discard_edit()
            for row in self._rows.as_tuple():
                row.discard_edit()
        display = self._presenter.present(
            colour,
            previous=previous,
            selector_lch=self._current_lch() if self._editing else None,
        )
        self._apply_display(
            display, sync_axes=not self._editing, coalesce_tracks=kind is ChangeKind.PREVIEW
        )

    def _apply_display(
        self, display: ReadoutDisplay, *, sync_axes: bool, coalesce_tracks: bool = False
    ) -> None:
        if sync_axes:
            self._lightness = display.selector_lch[0]
            self._preview_lightness = None
            self._rows.set_lch(*display.selector_lch)
        self._swatch.set_srgb8(display.srgb8)
        self._swatch.set_oog_visible(display.out_of_gamut)
        self._rows.set_handle_fallback(display.srgb8)
        self._swatch.set_revert_target(display.revert_hex)

        if coalesce_tracks and self._track_timer.remainingTime() > 0:
            self._pending_track_lch = display.selector_lch
        else:
            self._refresh_tracks(display.selector_lch)

    def _refresh_tracks(self, lch: tuple[float, float, float]) -> None:
        self._pending_track_lch = None
        self._track_presenter.refresh(self._rows, *lch)
        screen = self.screen()
        refresh_rate = screen.refreshRate() if screen is not None else 0.0
        self._track_timer.start(math.ceil(1000.0 / (refresh_rate if refresh_rate > 0 else 60.0)))

    def _refresh_pending_tracks(self) -> None:
        lch = self._pending_track_lch
        if lch is not None and self.isEnabled():
            self._refresh_tracks(lch)
        else:
            self._pending_track_lch = None

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._pending_track_lch is None:
            self._refresh_tracks(self._current_lch())

    def _current_lch(self) -> tuple[float, float, float]:
        lightness = self._lightness if self._preview_lightness is None else self._preview_lightness
        return lightness, self._row_c.value(), self.hue_intent

    def _emit_from_lch(
        self,
        lightness: float,
        chroma: float,
        hue_rad: float,
        committed: bool,
    ) -> None:
        intent = ColourIntent.from_lch(lightness, chroma, hue_rad)
        if committed:
            self._finish_user_commit(intent)
            return
        self._begin_edit()
        self.previewed.emit(intent)

    def _on_l_changed(self, lr: float, committed: bool) -> None:
        self._preview_lightness = color_math.lr_to_lightness(lr)
        self._emit_from_lch(*self._current_lch(), committed=committed)

    def _on_c_changed(self, value: float, committed: bool) -> None:
        l, _, h = self._current_lch()
        self._emit_from_lch(l, value, h, committed)

    def _on_h_changed(self, value_degrees: float, committed: bool) -> None:
        l, c, _ = self._current_lch()
        self._emit_from_lch(l, c, math.radians(value_degrees) % math.tau, committed)

    def _on_hex_committed(self, text: str) -> None:
        oklab = hex_to_oklab(text)
        if oklab is None:
            self._cancel_edit()
            return
        self._finish_user_commit(
            ColourIntent.from_oklab(oklab, achromatic_hue=self.hue_intent)
        )

    def _begin_edit(self) -> None:
        self._editing = True

    def _cancel_edit(self) -> None:
        if self._editing:
            self._editing = False
            self._preview_lightness = None
            self.edit_cancelled.emit()

    def _finish_user_commit(self, intent: ColourIntent) -> None:
        self._editing = False
        self._lightness = intent.selector_lch[0]
        self._preview_lightness = None
        self.committed.emit(intent)
