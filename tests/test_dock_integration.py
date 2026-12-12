import math

import numpy as np
import pytest

pytest.importorskip("pytestqt")
pytestmark = pytest.mark.qt

from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtWidgets

from tests.qt_helpers import accessible_child, send_mouse
from oklab_colour_picker.app.selector_model_cache import SelectorMode
from oklab_colour_picker.domain import color_math
from oklab_colour_picker.domain.colour_presentation import (
    PresentedColour,
    default_colour_presenter,
)
from oklab_colour_picker.domain.colour_state import ColourIntent
from oklab_colour_picker.app.controller import (
    ChangeKind,
    ColourPickerController,
    ColourSnapshot,
    normalize_oklab_for_krita,
)
from oklab_colour_picker.ui.dock import ColourPickerDockPanel
from oklab_colour_picker.ui.readout.axis import GradientSlider
from oklab_colour_picker.ui.readout.panel import ReadoutPanel
from oklab_colour_picker.ui.selectors import HueLightnessSliceDiskWidget
from tests.helpers import presented_colour


def _present(colour):
    return default_colour_presenter().present(colour)


def test_dock_panel_constructs_all_selector_views_and_switches_modes(qtbot):
    controller = FakeController()
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)

    assert [widget.objectName() for widget in panel.selector_widgets] == [
        "lightness-slice-selector",
        "hue-lightness-slice-selector",
        "lightness-chroma-slice-selector",
    ]
    assert panel.mode == SelectorMode.LIGHTNESS_SLICE

    assert isinstance(
        panel.selector_for_mode(SelectorMode.HUE_LIGHTNESS_SLICE),
        HueLightnessSliceDiskWidget,
    )

    panel.set_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE)

    assert panel.mode == SelectorMode.LIGHTNESS_CHROMA_SLICE
    assert panel.active_selector is panel.selector_for_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE)


def test_dock_panel_initializes_only_active_selector_view(qtbot):
    controller = FakeController()
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)

    assert tuple(panel._selectors) == (SelectorMode.LIGHTNESS_SLICE,)
    assert panel._tabs.count() == len(SelectorMode)
    assert panel._tabs.widget(0) is panel.selector_for_mode(SelectorMode.LIGHTNESS_SLICE)
    assert panel._tabs.widget(1).objectName() == "hue-lightness-slice-selector-placeholder"


def test_dock_panel_uses_current_foreground_on_construction(qtbot):
    colour = color_math.oklch_to_oklab([0.58, 0.07, math.pi / 3.0])
    controller = FakeController(selected_colour=colour)
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)

    for widget in panel.selector_widgets:
        np.testing.assert_allclose(widget.selected_colour, colour)
    _assert_readout_matches(panel, colour)


def test_active_slice_coordinate_change_refreshes_the_fallback_plane(qtbot):
    # Changing the active slice's fixed coordinate (here lightness, on the
    # fixed-lightness disk) and going out of gamut in the same step must project
    # onto the new plane - not a slice cached from the previous colour.
    controller = ColourPickerController(
        NormalizingForegroundAdapter(),
        scheduler=ImmediateTestScheduler(),
    )
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.LIGHTNESS_SLICE)
    seen = []
    controller.add_colour_listener(lambda snapshot: seen.append(snapshot.colour))
    hue = math.radians(95.0)

    controller.set_preview_colour(ColourIntent.from_lch(0.5, 0.05, hue))    # in gamut at L=0.5
    controller.set_preview_colour(ColourIntent.from_lch(0.95, 0.18, hue))   # new L, out of gamut

    assert not seen[-1].in_gamut
    assert seen[-1].resolved_lch[0] == pytest.approx(0.95, abs=1e-6)


def test_selector_widget_signals_emit_intent_not_presentation(qtbot):
    controller = FakeController(selected_colour=[0.5, 0.0, 0.0])
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE)
    active = panel.active_selector
    active.resize(120, 80)

    payloads = []
    active.previewed.connect(lambda colour: payloads.append(colour))
    active.committed.connect(lambda colour: payloads.append(colour))
    point = QtCore.QPoint(40, 20)

    send_mouse(active, "press", point)
    send_mouse(active, "release", point)

    assert payloads
    assert all(isinstance(payload, ColourIntent) for payload in payloads if payload is not None)
    assert not any(isinstance(payload, PresentedColour) for payload in payloads)


def test_real_controller_normalized_commit_echo_keeps_emitter_pinned(qtbot):
    # Regression: with the *real* controller the COMMIT broadcast carries
    # normalize_oklab_for_krita(committed). That 8-bit round trip shifts the
    # fixed slice coordinate enough that the rebuilt model no longer compares
    # equal, so a pre-show_colour set_model() used to knock the emitting
    # selector out of PINNED. The emitter must absorb its own normalized echo.
    controller = ColourPickerController(
        NormalizingForegroundAdapter(),
        scheduler=ImmediateTestScheduler(),
    )
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE)
    active = panel.active_selector
    active.resize(120, 80)
    click = QtCore.QPoint(20, 10)
    expected = active.model.selection_at_position((click.x(), click.y()), (120, 80))
    assert expected is not None

    send_mouse(active, "press", click)
    send_mouse(active, "release", click)

    assert active.indicator_position() == pytest.approx(
        (float(click.x()), float(click.y()))
    )


def test_real_controller_achromatic_hue_lightness_commit_keeps_emitter_pinned(qtbot):
    controller = ColourPickerController(
        NormalizingForegroundAdapter(
            color_math.oklch_to_oklab([0.5, 0.0, 0.0])
        ),
        scheduler=ImmediateTestScheduler(),
    )
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.HUE_LIGHTNESS_SLICE)
    active = panel.active_selector
    active.resize(121, 121)

    click = QtCore.QPoint(60, 20)
    send_mouse(active, "press", click)
    send_mouse(active, "release", click)

    assert active.indicator_position() == pytest.approx((float(click.x()), float(click.y())))


def test_achromatic_hue_slider_moves_hue_lightness_selector_indicator(qtbot):
    grey = color_math.oklch_to_oklab([0.5, 0.0, 0.0])
    controller = FakeController(selected_colour=grey)
    panel = ColourPickerDockPanel(controller)
    panel.resize(360, 320)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)
    panel.set_mode(SelectorMode.HUE_LIGHTNESS_SLICE)
    active = panel.active_selector
    active.resize(121, 121)

    click = QtCore.QPoint(60, 20)
    send_mouse(active, "press", click)
    send_mouse(active, "release", click)

    slider = accessible_child(panel, GradientSlider, "Hue slider")
    track = slider.track_rect()
    target_x = track.left() + round((track.width() - 1) * 210 / 360)
    target = QtCore.QPoint(target_x, track.center().y())
    send_mouse(slider, "press", target)
    send_mouse(slider, "release", target)

    displayed_hue = accessible_child(panel, QtWidgets.QDoubleSpinBox, "Hue").value()
    hue = math.radians(displayed_hue)
    lightness = accessible_child(panel, QtWidgets.QDoubleSpinBox, "Lightness").value()
    radius = (1.0 - lightness) * 60.0
    assert active.indicator_position() == pytest.approx(
        (
            60.0 + radius * math.cos(hue),
            60.0 - radius * math.sin(hue),
        ),
        abs=1.0,
    )
    assert displayed_hue == pytest.approx(210.0, abs=0.75)


def test_seeded_chromatic_hue_positions_later_achromatic_hue_lightness_indicator(qtbot):
    hue = math.radians(210.0)
    mid_lightness = color_math.lr_to_lightness(0.5)
    seed = color_math.oklch_to_oklab([mid_lightness, 0.05, hue])
    grey = color_math.oklch_to_oklab([mid_lightness, 0.0, 0.0])
    controller = FakeController(selected_colour=seed)
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.HUE_LIGHTNESS_SLICE)
    active = panel.active_selector
    active.resize(121, 121)

    panel.set_selected_colour(grey, committed=False)

    assert panel.findChild(ReadoutPanel).hue_intent == pytest.approx(hue)
    assert active.indicator_position() == pytest.approx(
        (
            60.0 + 30.0 * math.cos(hue),
            60.0 - 30.0 * math.sin(hue),
        )
    )


def test_preview_replaces_only_models_whose_fixed_coordinate_changes(qtbot):
    controller = FakeController()
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    for mode in SelectorMode:
        panel.selector_for_mode(mode)

    hue = 1.25
    panel.set_selected_colour(color_math.oklch_to_oklab([0.40, 0.06, hue]), committed=False)
    first_models = {
        mode: panel.selector_for_mode(mode).model
        for mode in SelectorMode
    }

    panel.set_selected_colour(color_math.oklch_to_oklab([0.65, 0.11, hue]), committed=False)

    assert panel.selector_for_mode(SelectorMode.LIGHTNESS_SLICE).model is not first_models[
        SelectorMode.LIGHTNESS_SLICE
    ]
    assert panel.selector_for_mode(SelectorMode.HUE_LIGHTNESS_SLICE).model is not first_models[
        SelectorMode.HUE_LIGHTNESS_SLICE
    ]
    assert panel.selector_for_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE).model is first_models[
        SelectorMode.LIGHTNESS_CHROMA_SLICE
    ]


def test_achromatic_hue_change_rebuilds_lightness_chroma_slice(qtbot):
    # Bug: at the L/C tab with chroma=0, changing hue (via the shared H
    # slider) had no effect on the slice because the cache coordinate
    # collapsed achromatic hue to 0. The slice is parameterized by hue,
    # so a hue change must rebuild the model regardless of chroma.
    grey = color_math.oklch_to_oklab([0.5, 0.0, 0.0])
    controller = FakeController(selected_colour=grey)
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE)
    active = panel.active_selector
    initial_hue = active.model.hue

    new_hue = math.radians(210.0)
    controller.emit_foreground(ColourIntent.from_lch(0.5, 0.0, new_hue))

    assert new_hue != pytest.approx(initial_hue)
    assert active.model.hue == pytest.approx(new_hue)


def test_lazy_selector_uses_latest_colour_when_first_built(qtbot):
    controller = FakeController()
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    colour = color_math.oklch_to_oklab([0.42, 0.06, math.pi / 4.0])

    panel.set_selected_colour(colour)
    assert SelectorMode.LIGHTNESS_CHROMA_SLICE not in panel._selectors

    widget = panel.selector_for_mode(SelectorMode.LIGHTNESS_CHROMA_SLICE)

    np.testing.assert_allclose(widget.selected_colour, colour)
    assert widget.indicator_position() is not None


def test_indicator_survives_slider_commit_on_active_selector(qtbot):
    controller = ColourPickerController(
        NormalizingForegroundAdapter(
            color_math.oklch_to_oklab([0.5, 0.05, math.radians(120.0)])
        ),
        scheduler=ImmediateTestScheduler(),
    )
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.LIGHTNESS_SLICE)
    panel.active_selector.resize(121, 121)

    editor = panel.findChild(QtWidgets.QDoubleSpinBox)
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClicks(editor, "0.600")
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return)

    widget = panel.active_selector
    assert editor.value() == pytest.approx(0.6)
    assert widget.indicator_position() is not None


def test_achromatic_hue_lightness_pick_carries_click_hue_to_controller(qtbot):
    seed = ColourIntent.from_lch(0.5, 0.0, math.radians(10.0))
    controller = FakeController(selected_colour=seed)
    panel = ColourPickerDockPanel(controller)
    qtbot.addWidget(panel)
    panel.set_mode(SelectorMode.HUE_LIGHTNESS_SLICE)
    active = panel.active_selector
    active.resize(121, 121)

    click = QtCore.QPoint(34, 90)
    expected_hue = math.atan2(60.0 - click.y(), click.x() - 60.0)
    send_mouse(active, "press", click)
    send_mouse(active, "release", click)

    assert controller.commits
    committed = controller.commits[-1]
    assert committed.chroma == pytest.approx(0.0, abs=1e-6)
    assert committed.hue == pytest.approx(expected_hue % math.tau, abs=1e-6)


def _assert_readout_matches(panel: ColourPickerDockPanel, colour) -> None:
    lightness, chroma, hue = ColourIntent.from_value(colour).selector_lch
    for name, expected, tolerance in (
        ("Lightness", color_math.lightness_to_lr(lightness), 1e-3),
        ("Chroma", chroma, 1e-3),
        ("Hue", math.degrees(hue), 0.1),
    ):
        field = accessible_child(panel, QtWidgets.QDoubleSpinBox, name)
        assert field.value() == pytest.approx(expected, abs=tolerance)


class FakeController:
    def __init__(self, selected_colour=None):
        self.previews = []
        self.commits = []
        self._foreground_listeners = []
        self._selected_intent = None if selected_colour is None else ColourIntent.from_value(selected_colour)
        self.sync_count = 0
        self._presenter = default_colour_presenter()
        self._fallback_strategy_provider = None

    @property
    def selected_colour(self):
        return None if self._selected_intent is None else self._selected_intent.paint_oklab

    @property
    def selected_intent(self):
        return self._selected_intent

    def set_preview_colour(self, colour):
        intent = None if colour is None else self._intent_from_value(colour)
        self.previews.append(intent)
        if colour is not None:
            self._broadcast(intent, ChangeKind.PREVIEW)

    def request_foreground_commit(self, colour):
        intent = None if colour is None else self._intent_from_value(colour)
        self.commits.append(intent)
        if colour is not None:
            self._broadcast(intent, ChangeKind.COMMIT)

    def sync_external_foreground(self):
        pass

    def cancel_edit(self):
        pass

    def request_revert(self):
        pass

    def add_colour_listener(self, listener):
        self._foreground_listeners.append(listener)
        if self._selected_intent is not None:
            listener(ColourSnapshot(self._present(self._selected_intent), ChangeKind.INITIAL))

    def remove_colour_listener(self, listener):
        self._foreground_listeners.remove(listener)

    def set_fallback_strategy_provider(self, provider):
        self._fallback_strategy_provider = provider

    def reproject(self):
        if self._selected_intent is not None:
            self._broadcast(self._selected_intent, ChangeKind.PREVIEW)

    def _present(self, intent):
        if self._fallback_strategy_provider is None:
            return self._presenter.present(intent)
        return self._presenter.with_fallback_strategy(
            self._fallback_strategy_provider(intent)
        ).present(intent)

    def _broadcast(self, colour, kind):
        self._selected_intent = self._intent_from_value(colour)
        snapshot = ColourSnapshot(self._present(self._selected_intent), kind)
        for listener in list(self._foreground_listeners):
            listener(snapshot)

    def emit_foreground(self, colour):
        self._broadcast(colour, ChangeKind.EXTERNAL)

    def _intent_from_value(self, colour):
        fallback_hue = 0.0 if self._selected_intent is None else self._selected_intent.hue
        return ColourIntent.from_value(colour, achromatic_hue=fallback_hue)


class ImmediateTestScheduler:
    def call_soon(self, callback):
        callback()


class NormalizingForegroundAdapter:
    def __init__(self, foreground=None):
        self.foreground = np.asarray(foreground if foreground is not None else [0.5, 0.0, 0.0])

    def active_view(self):
        return self

    def window_of(self, view):
        return self

    def write_foreground(self, view, oklab):
        self.foreground = normalize_oklab_for_krita(oklab)
        return self.foreground.copy()

    def read_foreground(self, view):
        return self.foreground.copy()
