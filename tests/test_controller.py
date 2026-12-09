import math

import numpy as np
import pytest

from oklab_colour_picker.domain import color_math
from oklab_colour_picker.domain.colour_state import ColourIntent
from oklab_colour_picker.domain.gamut_fallback import (
    ClippedSrgbFallbackStrategy,
    SliceProjectionFallbackStrategy,
)
from oklab_colour_picker.app.controller import ChangeKind, ColourPickerController, normalize_oklab_for_krita
from oklab_colour_picker.infrastructure.krita_adapter import KritaForegroundAdapter
from oklab_colour_picker.models import LightnessChromaSliceModel, LightnessSliceModel
from tests.helpers import FakeForegroundTimer


def _observe(observed):
    return lambda snapshot: observed.append((snapshot.colour.intent, snapshot.kind))


def _krita_bgra_with_alpha(rgb):
    return [float(rgb[2]), float(rgb[1]), float(rgb[0]), 1.0]


def test_foreground_commits_are_coalesced_to_latest_colour():
    scheduler = FakeScheduler()
    adapter = FakeKritaAdapter()
    controller = ColourPickerController(adapter, scheduler=scheduler)

    first = np.array([0.45, 0.01, 0.02])
    latest = np.array([0.62, -0.03, 0.04])
    controller.request_foreground_commit(first)
    controller.request_foreground_commit(latest)

    assert adapter.set_foreground_calls == []

    scheduler.run_pending()

    assert len(adapter.set_foreground_calls) == 1
    np.testing.assert_allclose(adapter.set_foreground_calls[0], latest)
    np.testing.assert_allclose(controller.selected_colour, normalize_oklab_for_krita(latest))


def test_duplicate_commits_are_suppressed_after_normalization():
    scheduler = FakeScheduler()
    adapter = FakeKritaAdapter()
    controller = ColourPickerController(adapter, scheduler=scheduler)
    colour = np.array([0.55, 0.02, -0.03])
    same_quantized_colour = normalize_oklab_for_krita(colour)

    controller.request_foreground_commit(colour)
    scheduler.run_pending()
    controller.request_foreground_commit(same_quantized_colour)
    scheduler.run_pending()

    assert len(adapter.set_foreground_calls) == 1


@pytest.fixture
def foreground_workflow():
    adapter = FakeKritaAdapter()
    scheduler = FakeScheduler()
    timer = FakeForegroundTimer()
    controller = ColourPickerController(adapter, scheduler=scheduler, foreground_timer=timer)
    return controller, adapter, scheduler, timer


def test_foreground_poll_keeps_a_draft_until_the_paint_changes(foreground_workflow):
    controller, adapter, scheduler, timer = foreground_workflow
    original = adapter.foreground_colour.copy()
    draft = color_math.srgb_to_oklab([0.2, 0.4, 0.7])
    controller.set_preview_colour(draft)
    timer.tick()
    np.testing.assert_allclose(controller.selected_colour, draft)

    controller.request_foreground_commit(draft)
    adapter.foreground_colour = color_math.srgb_to_oklab([0.6, 0.5, 0.2])
    timer.tick()
    scheduler.run_pending()
    assert adapter.set_foreground_calls == []
    np.testing.assert_allclose(controller.selected_colour, normalize_oklab_for_krita(adapter.foreground_colour))

    controller.request_revert()
    scheduler.run_pending()
    np.testing.assert_allclose(adapter.foreground_colour, normalize_oklab_for_krita(original))


def test_first_poll_with_a_document_publishes_its_foreground():
    adapter = FakeKritaAdapter()
    adapter.view = None
    timer = FakeForegroundTimer()
    controller = ColourPickerController(adapter, scheduler=FakeScheduler(), foreground_timer=timer)
    colours = []
    controller.add_colour_listener(lambda snapshot: colours.append(snapshot.colour.intent))

    adapter.view = object()
    timer.tick()

    assert len(colours) == 1
    assert colours[0].quantized_paint_equal(adapter.foreground_colour)


@pytest.mark.parametrize("visited", [False, True], ids=["new-canvas", "visited-canvas"])
def test_revert_tracks_the_window_foreground_across_document_switches(foreground_workflow, visited):
    controller, adapter, scheduler, timer = foreground_workflow
    first_view = adapter.view
    adapter.view = object()
    timer.tick()
    blue = color_math.srgb_to_oklab([0.2, 0.4, 0.7])
    green = color_math.srgb_to_oklab([0.2, 0.6, 0.4])
    for colour in (blue, green):
        controller.request_foreground_commit(colour)
        scheduler.run_pending()

    adapter.view = first_view if visited else object()
    timer.tick()
    controller.request_revert()
    scheduler.run_pending()

    np.testing.assert_allclose(adapter.foreground_colour, normalize_oklab_for_krita(blue))


def test_neutral_hue_survives_document_switch(foreground_workflow):
    controller, adapter, scheduler, timer = foreground_workflow
    hue = math.radians(210)
    controller.request_foreground_commit(ColourIntent.from_lch(0.5, 0, hue))
    scheduler.run_pending()
    assert controller.selected_intent.hue == pytest.approx(hue)

    adapter.view = object()
    timer.tick()

    assert controller.selected_intent.hue == pytest.approx(hue)


@pytest.mark.xfail(strict=True, reason="Losing the last canvas currently sends no update")
def test_last_document_close_notifies_the_dock_and_cancels_queued_write(foreground_workflow):
    controller, adapter, scheduler, timer = foreground_workflow
    updates = []
    controller.add_colour_listener(updates.append)
    updates.clear()
    controller.request_foreground_commit(color_math.srgb_to_oklab([0.2, 0.4, 0.7]))

    adapter.view = None
    timer.tick()
    scheduler.run_pending()

    assert adapter.set_foreground_calls == []
    assert updates


@pytest.mark.xfail(strict=True, reason="Cancelling without a draft currently broadcasts rollback")
def test_cancelling_unchanged_edit_leaves_the_current_display_alone(foreground_workflow):
    controller, adapter, scheduler, _ = foreground_workflow
    updates = []
    controller.add_colour_listener(updates.append)
    controller.request_foreground_commit(color_math.srgb_to_oklab([0.2, 0.4, 0.7]))
    scheduler.run_pending()
    updates.clear()

    controller.cancel_edit()

    assert len(adapter.set_foreground_calls) == 1
    assert updates == []


def test_removed_foreground_listener_does_not_receive_updates():
    adapter = FakeKritaAdapter()
    controller = ColourPickerController(adapter, scheduler=FakeScheduler())
    observed = []
    listener = _observe(observed)
    controller.add_colour_listener(listener)
    controller.remove_colour_listener(listener)

    adapter.foreground_colour = np.array([0.48, 0.02, 0.01])
    controller.sync_external_foreground()

    assert [kind for _, kind in observed] == [ChangeKind.INITIAL]


def test_raising_foreground_listener_does_not_block_later_listeners():
    adapter = FakeKritaAdapter()
    controller = ColourPickerController(adapter, scheduler=FakeScheduler())
    observed = []

    def raising_listener(_snapshot):
        raise RuntimeError("deleted widget")

    controller.add_colour_listener(raising_listener)
    controller.add_colour_listener(_observe(observed))
    adapter.foreground_colour = np.array([0.48, 0.02, 0.01])

    controller.sync_external_foreground()
    assert [kind for _, kind in observed] == [ChangeKind.INITIAL, ChangeKind.EXTERNAL]


def test_krita_adapter_returns_none_without_active_window():
    adapter = KritaForegroundAdapter(FakeKrita(active_window=None))

    assert adapter.active_view() is None


def test_krita_adapter_returns_none_without_active_view():
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=None)))

    assert adapter.active_view() is None


def test_krita_adapter_reads_srgb_foreground_without_converting():
    managed = FakeManagedColor(components=_krita_bgra_with_alpha([0.25, 0.5, 0.75]))
    view = FakeView(foreground_color=managed)
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=view)))

    np.testing.assert_allclose(
        adapter.read_foreground(view),
        color_math.srgb_to_oklab([0.25, 0.5, 0.75]),
    )
    assert managed.set_color_space_calls == []


def test_krita_adapter_converts_non_srgb_foreground_via_krita_converter():
    managed = FakeManagedColor(
        model="CMYK",
        depth="U16",
        profile="Chemical proof",
        components_after_conversion=_krita_bgra_with_alpha([0.25, 0.5, 0.75]),
    )
    view = FakeView(foreground_color=managed)
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=view)))

    np.testing.assert_allclose(
        adapter.read_foreground(view),
        color_math.srgb_to_oklab([0.25, 0.5, 0.75]),
    )
    assert managed.set_color_space_calls == [("RGBA", "U8", "sRGB-elle-V2-srgbtrc.icc")]


def test_krita_adapter_converts_linear_srgb_foreground_via_krita_converter():
    managed = FakeManagedColor(
        depth="F32",
        profile="krita-2.5, lcms sRGB built-in with linear gamma TRC",
        components_after_conversion=_krita_bgra_with_alpha([0.25, 0.5, 0.75]),
    )
    view = FakeView(foreground_color=managed)
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=view)))

    np.testing.assert_allclose(
        adapter.read_foreground(view),
        color_math.srgb_to_oklab([0.25, 0.5, 0.75]),
    )
    assert managed.set_color_space_calls == [("RGBA", "U8", "sRGB-elle-V2-srgbtrc.icc")]


def test_krita_adapter_returns_none_when_conversion_raises():
    managed = FakeManagedColor(
        model="CMYK",
        profile="Chemical proof",
        set_color_space_raises=RuntimeError("no converter available"),
    )
    view = FakeView(foreground_color=managed)
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=view)))

    assert adapter.read_foreground(view) is None


def test_krita_adapter_returns_none_when_conversion_reports_failure():
    managed = FakeManagedColor(
        model="CMYK",
        depth="U16",
        profile="Chemical proof",
        components=[0.1, 0.2, 0.3, 0.4],
        set_color_space_result=False,
    )
    view = FakeView(foreground_color=managed)
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=view)))

    assert adapter.read_foreground(view) is None


def test_krita_adapter_clips_normalized_components_above_one():
    managed = FakeManagedColor(components=_krita_bgra_with_alpha([1.2, 0.5, 0.25]))
    view = FakeView(foreground_color=managed)
    adapter = KritaForegroundAdapter(FakeKrita(active_window=FakeWindow(active_view=view)))

    expected = color_math.srgb_to_oklab([1.0, 0.5, 0.25])
    actual = adapter.read_foreground(view)

    np.testing.assert_allclose(actual, expected)


def test_krita_adapter_writes_components_in_bgra_order():
    managed = FakeManagedColor()
    view = FakeView(foreground_color=managed)

    def factory(*args, **kwargs):
        return managed

    adapter = KritaForegroundAdapter(
        FakeKrita(active_window=FakeWindow(active_view=view)),
        managed_color_factory=factory,
    )

    red_oklab = color_math.srgb_to_oklab([1.0, 0.0, 0.0])
    adapter.write_foreground(view, red_oklab)

    assert len(view.set_foreground_calls) == 1
    np.testing.assert_allclose(managed.components(), _krita_bgra_with_alpha([1.0, 0.0, 0.0]), atol=1e-6)


def test_krita_adapter_quantizes_white_before_writing_u8_components():
    managed = FakeManagedColor()
    view = FakeView(foreground_color=managed)

    def factory(*args, **kwargs):
        return managed

    adapter = KritaForegroundAdapter(
        FakeKrita(active_window=FakeWindow(active_view=view)),
        managed_color_factory=factory,
    )

    adapter.write_foreground(view, np.array([1.0, 0.0, 0.0]))

    assert managed.components() == _krita_bgra_with_alpha([1.0, 1.0, 1.0])


def test_krita_adapter_returns_readback_colour_after_setting_foreground():
    readback = FakeManagedColor(components=_krita_bgra_with_alpha([0.25, 0.5, 0.75]))
    view = FakeView(foreground_color=readback)
    adapter = KritaForegroundAdapter(
        FakeKrita(active_window=FakeWindow(active_view=view)),
        managed_color_factory=FakeManagedColor,
    )

    actual = adapter.write_foreground(view, [0.5, 0.0, 0.0])

    assert len(view.set_foreground_calls) == 1
    np.testing.assert_allclose(actual, adapter.read_foreground(view))


def test_out_of_gamut_commit_writes_the_active_slice_projection():
    scheduler = FakeScheduler()
    adapter = FakeKritaAdapter()
    controller = ColourPickerController(adapter, scheduler=scheduler)
    hue = math.radians(95.0)
    lightness = 0.5
    model = LightnessChromaSliceModel(hue=hue)
    controller.set_fallback_strategy_provider(lambda _intent: SliceProjectionFallbackStrategy(model))
    chroma = float(color_math.max_chroma_for_lh(lightness, hue)) * 1.5
    intent = ColourIntent.from_lch(lightness, chroma, hue)
    projected = ColourIntent.from_lch(*model.project_onto_slice(intent.selector_lch))

    controller.request_foreground_commit(intent)
    scheduler.run_pending()

    assert len(adapter.set_foreground_calls) == 1
    # Krita receives the on-plane projection, not the raw out-of-gamut pick.
    np.testing.assert_allclose(adapter.set_foreground_calls[0], projected.paint_oklab, atol=1e-9)
    np.testing.assert_allclose(controller.selected_colour, projected.quantized_paint_oklab)


def test_in_gamut_commit_is_written_raw_under_a_slice_strategy():
    scheduler = FakeScheduler()
    adapter = FakeKritaAdapter()
    controller = ColourPickerController(adapter, scheduler=scheduler)
    hue = math.radians(95.0)
    model = LightnessChromaSliceModel(hue=hue)
    controller.set_fallback_strategy_provider(lambda _intent: SliceProjectionFallbackStrategy(model))
    intent = ColourIntent.from_lch(0.5, 0.04, hue)

    controller.request_foreground_commit(intent)
    scheduler.run_pending()

    assert len(adapter.set_foreground_calls) == 1
    np.testing.assert_allclose(adapter.set_foreground_calls[0], intent.paint_oklab, atol=1e-12)


def test_fallback_strategy_provider_is_pulled_for_each_presented_colour():
    # A fixed-lightness plane rebuilt from each colour: presenting a new
    # lightness must project onto that lightness, never a stale earlier one.
    scheduler = FakeScheduler()
    controller = ColourPickerController(FakeKritaAdapter(), scheduler=scheduler)
    controller.set_fallback_strategy_provider(
        lambda intent: SliceProjectionFallbackStrategy(
            LightnessSliceModel(lightness=intent.selector_lch[0])
        )
    )
    seen = []
    controller.add_colour_listener(lambda snapshot: seen.append(snapshot.colour))
    hue = math.radians(95.0)

    controller.set_preview_colour(ColourIntent.from_lch(0.5, 0.05, hue))   # in gamut
    controller.set_preview_colour(ColourIntent.from_lch(0.9, 0.2, hue))    # new plane, OOG

    assert not seen[-1].in_gamut
    assert seen[-1].resolved_lch[0] == pytest.approx(0.9, abs=1e-9)


def test_set_fallback_strategy_provider_is_pure_registration():
    scheduler = FakeScheduler()
    controller = ColourPickerController(FakeKritaAdapter(), scheduler=scheduler)
    controller.request_foreground_commit(ColourIntent.from_lch(0.5, 0.05, 0.0))
    scheduler.run_pending()
    observed = []
    controller.add_colour_listener(lambda snapshot: observed.append(snapshot))
    observed.clear()

    controller.set_fallback_strategy_provider(lambda _intent: ClippedSrgbFallbackStrategy())

    assert observed == []  # installs policy only; never broadcasts


class FakeScheduler:
    def __init__(self):
        self._callbacks = []

    def call_soon(self, callback):
        self._callbacks.append(callback)

    def run_pending(self):
        callbacks = self._callbacks
        self._callbacks = []
        for callback in callbacks:
            callback()


class FakeKritaAdapter:
    def __init__(self):
        self.foreground_colour = np.array([0.5, 0.0, 0.0])
        self.set_foreground_calls = []
        self.view = object()

    def active_view(self):
        return self.view

    def window_of(self, view):
        return self

    def write_foreground(self, view, oklab):
        self.set_foreground_calls.append(np.asarray(oklab).copy())
        self.foreground_colour = normalize_oklab_for_krita(oklab)
        return self.foreground_colour

    def read_foreground(self, view):
        return self.foreground_colour


class FakeKrita:
    def __init__(self, *, active_window):
        self._active_window = active_window

    def activeWindow(self):
        return self._active_window


class FakeWindow:
    def __init__(self, *, active_view):
        self._active_view = active_view

    def activeView(self):
        return self._active_view


class FakeView:
    def __init__(self, *, foreground_color):
        self._foreground_color = foreground_color
        self.set_foreground_calls = []

    def foregroundColor(self):
        return self._foreground_color

    def setForeGroundColor(self, managed):
        self.set_foreground_calls.append(managed)


class FakeManagedColor:
    def __init__(
        self,
        *managed_color_args,
        components=None,
        model="RGBA",
        depth="U8",
        profile="sRGB-elle-V2-srgbtrc.icc",
        components_after_conversion=None,
        set_color_space_raises=None,
        set_color_space_result=True,
    ):
        self._components = components if components is not None else [0.75, 0.5, 0.25, 1.0]
        self._model = model
        self._depth = depth
        self._profile = profile
        self._components_after_conversion = components_after_conversion
        self._set_color_space_raises = set_color_space_raises
        self._set_color_space_result = set_color_space_result
        self.set_color_space_calls = []

    def setComponents(self, components):
        self._components = components

    def components(self):
        return self._components

    def colorModel(self):
        return self._model

    def colorDepth(self):
        return self._depth

    def colorProfile(self):
        return self._profile

    def setColorSpace(self, model, depth, profile):
        if self._set_color_space_raises is not None:
            raise self._set_color_space_raises
        self.set_color_space_calls.append((model, depth, profile))
        if self._set_color_space_result is False:
            return False
        self._model = model
        self._depth = depth
        self._profile = profile
        if self._components_after_conversion is not None:
            self._components = list(self._components_after_conversion)
        return self._set_color_space_result
