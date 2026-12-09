"""Qt dock content for the OKLab colour picker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtWidgets

from oklab_colour_picker.app.selector_model_cache import (
    SelectorMode,
    SelectorModelCache,
)
from oklab_colour_picker.domain.colour_state import ColourIntent
from oklab_colour_picker.app.controller import ColourListener, ColourSnapshot, FallbackStrategyProvider
from oklab_colour_picker.models import SelectorModel
from oklab_colour_picker.ui.readout import ReadoutPanel
from oklab_colour_picker.ui.selectors.selector import SelectorWidget


class DockController(Protocol):
    @property
    def selected_intent(self) -> ColourIntent | None:
        ...

    def cancel_edit(self) -> None:
        ...

    def set_preview_colour(self, oklab: ColourIntent | Sequence[float]) -> None:
        ...

    def request_foreground_commit(self, oklab: ColourIntent | Sequence[float]) -> None:
        ...

    def request_revert(self) -> None:
        ...

    def add_colour_listener(self, listener: ColourListener) -> None:
        ...

    def remove_colour_listener(self, listener: ColourListener) -> None:
        ...

    def sync_external_foreground(self) -> None:
        ...

    def set_fallback_strategy_provider(self, provider: FallbackStrategyProvider | None) -> None:
        ...

    def reproject(self) -> None:
        ...


WidgetFactory = Callable[[SelectorModel, QtWidgets.QWidget], SelectorWidget]


@dataclass(frozen=True)
class ModeSpec:
    label: str
    object_name: str
    widget_factory: WidgetFactory


def _selector_widget(model: SelectorModel, parent: QtWidgets.QWidget) -> SelectorWidget:
    return SelectorWidget(model, parent)


def _lightness_slice_widget(model: SelectorModel, parent: QtWidgets.QWidget) -> SelectorWidget:
    from oklab_colour_picker.ui.selectors.lightness_slice_disk import LightnessSliceDiskWidget

    return LightnessSliceDiskWidget(model, parent)


def _hue_lightness_slice_widget(
    model: SelectorModel,
    parent: QtWidgets.QWidget,
) -> SelectorWidget:
    from oklab_colour_picker.ui.selectors.hue_lightness_slice_disk import (
        HueLightnessSliceDiskWidget,
    )

    return HueLightnessSliceDiskWidget(model, parent)


MODE_SPECS = {
    SelectorMode.LIGHTNESS_SLICE: ModeSpec(
        "Hue/Chroma",
        "lightness-slice-selector",
        _lightness_slice_widget,
    ),
    SelectorMode.HUE_LIGHTNESS_SLICE: ModeSpec(
        "Hue/Lightness",
        "hue-lightness-slice-selector",
        _hue_lightness_slice_widget,
    ),
    SelectorMode.LIGHTNESS_CHROMA_SLICE: ModeSpec(
        "Lightness/Chroma",
        "lightness-chroma-slice-selector",
        _selector_widget,
    ),
}

DEFAULT_INTENT = ColourIntent.from_lch(0.5, 0.0, 0.0)


class ColourPickerDockPanel(QtWidgets.QWidget):
    """Build and synchronize the selector widgets shown inside the docker."""

    def __init__(
        self,
        controller: DockController,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._current_snapshot: ColourSnapshot | None = None
        self._selector_modes = tuple(MODE_SPECS)
        self._tabs = QtWidgets.QTabWidget(self)
        self._selectors: dict[SelectorMode, SelectorWidget] = {}
        self._selector_model_cache = SelectorModelCache()
        self._readout_panel = ReadoutPanel(self)
        self._connect_editor(self._readout_panel)
        self._readout_panel.revert_requested.connect(self._controller.request_revert)
        self._build_selector_tabs()
        self._build_layout()
        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._controller.set_fallback_strategy_provider(
            lambda intent: self._selector_model_cache.fallback_strategy_for(self.mode, intent)
        )
        self.setEnabled(False)
        listener = self._on_colour_changed
        controller.add_colour_listener(listener)

        def disconnect() -> None:
            controller.remove_colour_listener(listener)
            controller.set_fallback_strategy_provider(None)

        self.destroyed.connect(disconnect)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._controller.sync_external_foreground)

    @property
    def selector_widgets(self) -> tuple[SelectorWidget, ...]:
        return tuple(self.selector_for_mode(mode) for mode in SelectorMode)

    @property
    def mode(self) -> SelectorMode:
        index = self._tabs.currentIndex()
        if 0 <= index < len(self._selector_modes):
            return self._selector_modes[index]
        return self._selector_modes[0]

    @property
    def active_selector(self) -> SelectorWidget:
        return self.selector_for_mode(self.mode)

    def selector_for_mode(self, mode: SelectorMode | str) -> SelectorWidget:
        return self._ensure_selector(SelectorMode(mode))

    def set_mode(self, mode: SelectorMode | str) -> None:
        selector_mode = SelectorMode(mode)
        self._ensure_selector(selector_mode)
        self._tabs.setCurrentIndex(self._tab_index_for_mode(selector_mode))

    def set_selected_colour(
        self, oklab: Sequence[float], *, committed: bool = True
    ) -> None:
        if committed:
            self._commit_edit(oklab)
        else:
            self._controller.set_preview_colour(oklab)

    def _on_colour_changed(self, snapshot: ColourSnapshot | None) -> None:
        if snapshot is None:
            self._readout_panel.discard_pending_track_refresh()
            self.setEnabled(False)
        else:
            self._show_snapshot(snapshot)

    def _show_snapshot(self, snapshot: ColourSnapshot) -> None:
        self._current_snapshot = snapshot
        self._readout_panel.show_colour(snapshot.colour, snapshot.kind, previous=snapshot.previous)
        for mode, widget in self._selectors.items():
            self._show_on_selector(widget, mode, snapshot)
        self.setEnabled(True)

    def _show_on_selector(
        self, widget: SelectorWidget, mode: SelectorMode, snapshot: ColourSnapshot
    ) -> None:
        colour = snapshot.colour
        widget.show_colour(
            colour,
            snapshot.kind,
            model_factory=lambda: self._selector_model_cache.model_for(mode, colour.intent),
        )

    def _build_selector_tabs(self) -> None:
        for mode in self._selector_modes:
            if mode == self._selector_modes[0]:
                widget = self._ensure_selector(mode)
            else:
                widget = QtWidgets.QWidget(self)
                widget.setObjectName(f"{_mode_spec(mode).object_name}-placeholder")
            self._tabs.addTab(widget, _mode_spec(mode).label)

    def _on_tab_changed(self, index: int) -> None:
        if 0 <= index < len(self._selector_modes):
            self._ensure_selector(self._selector_modes[index])
        self._controller.reproject()

    def _ensure_selector(self, mode: SelectorMode) -> SelectorWidget:
        existing = self._selectors.get(mode)
        if existing is not None:
            return existing

        snapshot = self._current_snapshot
        if snapshot:
            seed = snapshot.colour.intent
        else:
            seed = self._controller.selected_intent or DEFAULT_INTENT
        spec = _mode_spec(mode)
        widget = spec.widget_factory(self._selector_model_cache.model_for(mode, seed), self)
        widget.setObjectName(spec.object_name)
        self._connect_editor(widget)
        self._selectors[mode] = widget
        if snapshot:
            self._show_on_selector(widget, mode, snapshot)

        index = self._tab_index_for_mode(mode)
        if index < self._tabs.count():
            current_index = self._tabs.currentIndex()
            placeholder = self._tabs.widget(index)
            self._tabs.removeTab(index)
            self._tabs.insertTab(index, widget, spec.label)
            if placeholder is not None:
                placeholder.deleteLater()
            if current_index == index:
                self._tabs.setCurrentIndex(index)
        return widget

    def _tab_index_for_mode(self, mode: SelectorMode) -> int:
        return self._selector_modes.index(mode)

    def _build_layout(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(self._tabs)
        layout.addWidget(self._readout_panel)

    def _connect_editor(self, editor: SelectorWidget | ReadoutPanel) -> None:
        editor.previewed.connect(self._controller.set_preview_colour)
        editor.committed.connect(self._commit_edit)
        editor.edit_cancelled.connect(self._controller.cancel_edit)

    def _commit_edit(self, intent: ColourIntent | Sequence[float]) -> None:
        self._readout_panel.discard_pending_track_refresh()
        self._controller.request_foreground_commit(intent)


def _mode_spec(mode: SelectorMode) -> ModeSpec:
    return MODE_SPECS[mode]
