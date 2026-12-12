"""Tests for the expanded LCH readout panel."""

import math

import numpy as np
import pytest

pytest.importorskip("pytestqt")
pytestmark = pytest.mark.qt

from oklab_colour_picker.infrastructure.qt_facade import QtCore, QtWidgets

from tests.qt_helpers import accessible_child, rendered_rgb, send_mouse
from oklab_colour_picker.app.controller import ChangeKind
from oklab_colour_picker.domain import color_math
from oklab_colour_picker.domain.colour_state import ColourIntent
from oklab_colour_picker.ui.readout.axis import GradientSlider
from oklab_colour_picker.ui.readout.panel import ReadoutPanel
from tests.helpers import presented_colour


# -- pure helpers -----------------------------------------------------------


def _paint_oklab(colour):
    return ColourIntent.from_value(colour).paint_oklab


def _panel() -> ReadoutPanel:
    return ReadoutPanel()


def _present(colour, *, srgb8=None, in_gamut=True, fallback=None):
    intent = ColourIntent.from_value(colour)
    return presented_colour(
        intent,
        srgb8=_srgb8(intent.paint_oklab) if srgb8 is None else srgb8,
        in_gamut=in_gamut,
        fallback=fallback,
    )


def _show(panel: ReadoutPanel, colour, kind: ChangeKind) -> None:
    panel.show_colour(_present(colour), kind)


def _srgb8(oklab) -> tuple[int, int, int]:
    srgb8 = color_math.quantize_srgb8(color_math.oklab_to_srgb(oklab))
    return tuple(int(v) for v in srgb8)


def _number(panel, name):
    return accessible_child(panel, QtWidgets.QDoubleSpinBox, name)


def _slider(panel, name):
    return accessible_child(panel, GradientSlider, f"{name} slider")


def _hex_editor(panel):
    return accessible_child(panel, QtWidgets.QLineEdit, "Hex colour")


def _track_point(slider, fraction):
    track = slider.track_rect()
    return QtCore.QPoint(track.left() + round((track.width() - 1) * fraction), track.center().y())


def _handle_colour(slider):
    track = slider.track_rect()
    point = QtCore.QPoint(slider.handle_x_center(track), track.center().y())
    return rendered_rgb(slider, point)[0]


def _commit_text(qtbot, editor, text):
    qtbot.mouseClick(editor, QtCore.Qt.MouseButton.LeftButton)
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_A, QtCore.Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClicks(editor, text)
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return)


def test_readout_panel_displays_lightness_chroma_and_hue(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    _show(panel, ColourIntent.from_lch(color_math.lr_to_lightness(0.62), 0.11, math.radians(245)), ChangeKind.COMMIT)

    assert _number(panel, "Lightness").value() == pytest.approx(0.62)
    assert _number(panel, "Chroma").value() == pytest.approx(0.11)
    assert _number(panel, "Hue").value() == pytest.approx(245.0)


def test_readout_lightness_half_is_perceptual_mid_grey(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.resize(320, 200)
    panel.show()
    _show(panel, color_math.srgb_to_oklab(np.array([119, 119, 119]) / 255.0), ChangeKind.COMMIT)
    assert _number(panel, "Lightness").value() == pytest.approx(0.5)

    _show(panel, ColourIntent.from_lch(0.2, 0.0, 0.0), ChangeKind.COMMIT)
    with qtbot.waitSignal(panel.committed) as commit:
        _commit_text(qtbot, _number(panel, "Lightness"), "0.5")

    assert _srgb8(_paint_oklab(commit.args[0])) == (119, 119, 119)


@pytest.mark.parametrize(
    ("axis", "text", "expected_chroma", "expected_hue"),
    [("Hue", "300", 0.1, 300), ("Chroma", "0.12", 0.12, 290)],
)
def test_readout_hue_and_chroma_edits_preserve_lightness(
    qtbot, axis, text, expected_chroma, expected_hue
):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.show()
    original = ColourIntent.from_lch(0.5, 0.1, math.radians(290))
    _show(panel, original, ChangeKind.COMMIT)

    with qtbot.waitSignals([panel.previewed, panel.committed], order="strict") as signals:
        _commit_text(qtbot, _number(panel, axis), text)

    for signal in signals.all_signals_and_args:
        intent = signal.args[0]
        assert intent.lightness == original.lightness
        assert intent.chroma == pytest.approx(expected_chroma)
        assert intent.hue == pytest.approx(math.radians(expected_hue))


def test_readout_panel_preserves_hue_intent_at_zero_chroma(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.resize(320, 200)
    panel.show()
    _show(panel, ColourIntent.from_lch(0.5, 0, 0), ChangeKind.COMMIT)

    hue_slider = _slider(panel, "Hue")
    point = _track_point(hue_slider, 210 / 360)
    send_mouse(hue_slider, "press", point)
    displayed_hue = _number(panel, "Hue").value()
    assert displayed_hue == pytest.approx(210, abs=2)

    with qtbot.waitSignal(panel.committed) as commit:
        send_mouse(hue_slider, "release", point)
    intent = commit.args[0]
    _show(panel, intent, ChangeKind.COMMIT)
    assert _number(panel, "Hue").value() == pytest.approx(displayed_hue)
    assert _number(panel, "Chroma").value() == 0

    echoed = ColourIntent.from_value(intent.quantized_paint_oklab, achromatic_hue=panel.hue_intent)
    _show(panel, echoed, ChangeKind.COMMIT)
    assert _number(panel, "Hue").value() == pytest.approx(displayed_hue)
    assert _number(panel, "Chroma").value() == 0


def test_readout_panel_greyscale_hex_commit_preserves_hue_intent(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.resize(320, 200)
    panel.show()
    _show(panel, ColourIntent.from_lch(0.5, 0, 0), ChangeKind.COMMIT)
    _commit_text(qtbot, _number(panel, "Hue"), "210")

    with qtbot.waitSignal(panel.committed) as commit:
        _commit_text(qtbot, _hex_editor(panel), "#808080")

    assert commit.args[0].hue == pytest.approx(math.radians(210))
    assert _number(panel, "Hue").value() == pytest.approx(210)
    assert _number(panel, "Chroma").value() == 0


def test_readout_panel_slider_preview_updates_swatch_and_handle(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.resize(320, 200)
    panel.show()
    _show(panel, ColourIntent.from_lch(0.5, 0.05, 0), ChangeKind.COMMIT)
    panel.previewed.connect(
        lambda intent: panel.show_colour(_present(intent, srgb8=(23, 45, 67)), ChangeKind.PREVIEW)
    )

    hue_slider = _slider(panel, "Hue")
    point = _track_point(hue_slider, 0.5)
    with qtbot.waitSignal(panel.previewed):
        send_mouse(hue_slider, "press", point)

    assert _hex_editor(panel).text() == "#172d43"
    assert _handle_colour(hue_slider) == (23, 45, 67)
    send_mouse(hue_slider, "release", point)


def test_readout_panel_resize_refreshes_tracks_from_current_edit_values(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.resize(320, 200)
    panel.show()
    _show(panel, ColourIntent.from_lch(0.2, 0.05, 0.5), ChangeKind.COMMIT)

    lightness_slider = _slider(panel, "Lightness")
    point = _track_point(lightness_slider, 0.75)
    with qtbot.waitSignal(panel.previewed) as preview:
        send_mouse(lightness_slider, "press", point)
    panel.resize(360, 220)
    QtWidgets.QApplication.sendPostedEvents()

    reference = _panel()
    qtbot.addWidget(reference)
    reference.resize(panel.size())
    reference.show()
    _show(reference, preview.args[0], ChangeKind.COMMIT)

    chroma_track = _slider(panel, "Chroma")
    expected_track = _slider(reference, "Chroma")
    assert rendered_rgb(chroma_track, _track_point(chroma_track, 0.23)) == rendered_rgb(
        expected_track, _track_point(expected_track, 0.23)
    )
    send_mouse(lightness_slider, "release", _track_point(lightness_slider, 0.75))


def test_readout_slider_click_jumps_to_clicked_position(qtbot):
    panel = _panel()
    panel.resize(320, 200)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)

    _show(panel, color_math.oklch_to_oklab([0.2, 0.05, 0.0]), ChangeKind.COMMIT)
    commits: list[np.ndarray] = []
    previews: list[np.ndarray] = []
    panel.previewed.connect(lambda colour: previews.append(_paint_oklab(colour)))
    panel.committed.connect(lambda colour: commits.append(_paint_oklab(colour)))

    slider = _slider(panel, "Lightness")
    track = slider.track_rect()
    target_x = track.left() + int(round(track.width() * 0.75))
    target = QtCore.QPoint(target_x, track.center().y())
    send_mouse(slider, "press", target)
    send_mouse(slider, "release", target)

    assert previews
    assert commits
    lightness, _, _ = color_math.oklab_to_oklch(commits[-1])
    assert color_math.lightness_to_lr(lightness) == pytest.approx(0.75, abs=0.02)


def test_readout_slider_drag_previews_and_commits_release_position(qtbot):
    panel = _panel()
    panel.resize(320, 200)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)

    _show(panel, color_math.oklch_to_oklab([0.2, 0.05, 0.0]), ChangeKind.COMMIT)
    commits: list[np.ndarray] = []
    previews: list[np.ndarray] = []
    panel.previewed.connect(lambda colour: previews.append(_paint_oklab(colour)))
    panel.committed.connect(lambda colour: commits.append(_paint_oklab(colour)))

    slider = _slider(panel, "Lightness")
    track = slider.track_rect()
    start = QtCore.QPoint(track.left() + int(round(track.width() * 0.25)), track.center().y())
    middle = QtCore.QPoint(track.left() + int(round(track.width() * 0.50)), track.center().y())
    end = QtCore.QPoint(track.left() + int(round(track.width() * 0.75)), track.center().y())

    send_mouse(slider, "press", start)
    send_mouse(slider, "move", middle)
    send_mouse(slider, "release", end)

    assert len(previews) >= 2
    assert len(commits) == 1
    preview_lr = [color_math.lightness_to_lr(color_math.oklab_to_oklch(colour)[0]) for colour in previews]
    assert any(value == pytest.approx(0.50, abs=0.02) for value in preview_lr)
    committed_lightness, _, _ = color_math.oklab_to_oklch(commits[0])
    assert color_math.lightness_to_lr(committed_lightness) == pytest.approx(0.75, abs=0.02)


def test_readout_panel_hex_field_reflects_current_colour(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)

    oklab = color_math.srgb_to_oklab(np.array([0x4A, 0x8F, 0xB2]) / 255.0)
    _show(panel, oklab, ChangeKind.COMMIT)

    assert _hex_editor(panel).text() == "#4a8fb2"


def test_readout_panel_hex_edit_emits_committed_colour(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.show()

    with qtbot.waitSignal(panel.committed) as commit:
        _commit_text(qtbot, _hex_editor(panel), "#4a8fb2")

    expected = color_math.srgb_to_oklab(np.array([0x4A, 0x8F, 0xB2]) / 255.0)
    np.testing.assert_allclose(_paint_oklab(commit.args[0]), expected, atol=1e-4)


def test_readout_panel_out_of_gamut_warning_visibility(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.show()
    warning = accessible_child(panel, QtWidgets.QLabel, "Out of sRGB gamut")

    _show(panel, ColourIntent.from_lch(0.5, 0, 0), ChangeKind.COMMIT)
    assert not warning.isVisible()

    intent = ColourIntent.from_lch(0.6, color_math.SRGB_MAX_CHROMA, 0)
    panel.show_colour(presented_colour(intent, in_gamut=False), ChangeKind.COMMIT)
    assert warning.isVisible()


def test_readout_panel_uses_shared_fallback_rgb_for_swatch_and_handles(qtbot):
    panel = _panel()
    qtbot.addWidget(panel)
    panel.resize(320, 200)
    panel.show()
    intent = ColourIntent.from_lch(0.6, color_math.SRGB_MAX_CHROMA, 0)

    panel.show_colour(presented_colour(intent, srgb8=(23, 45, 67), in_gamut=False), ChangeKind.COMMIT)

    assert _hex_editor(panel).text() == "#172d43"
    for name in ("Lightness", "Chroma", "Hue"):
        assert _handle_colour(_slider(panel, name)) == (23, 45, 67)
