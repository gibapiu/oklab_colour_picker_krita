import math

import numpy as np
import pytest

from oklab_colour_picker.domain import color_math
from oklab_colour_picker.render import renderers
from oklab_colour_picker.render.renderers import render_rgba
from oklab_colour_picker.models import (
    LightnessChromaSliceModel,
    HueLightnessSliceModel,
    LightnessSliceModel,
)


@pytest.mark.parametrize(
    "model",
    [
        LightnessSliceModel(lightness=0.55),
        HueLightnessSliceModel(chroma=0.05),
        LightnessChromaSliceModel(hue=1.25),
    ],
)
def test_renderers_return_uint8_rgba_buffers(model):
    actual = render_rgba(model, (23, 17))

    assert actual.shape == (17, 23, 4)
    assert actual.dtype == np.uint8


@pytest.mark.parametrize("size", [(1, 10), (10, 1)])
def test_renderers_reject_degenerate_sizes(size):
    with pytest.raises(ValueError, match="at least 2x2"):
        render_rgba(LightnessSliceModel(lightness=0.55), size)


def test_render_rgba_returns_mutable_copy_without_corrupting_cache():
    model = LightnessSliceModel(lightness=0.55)
    original = render_rgba(model, (17, 17))

    original[:, :, :] = 0
    actual = render_rgba(model, (17, 17))

    assert np.count_nonzero(actual[..., 3]) > 0


@pytest.mark.parametrize(
    ("model", "size", "probes"),
    [
        (
            LightnessSliceModel(lightness=0.55),
            (33, 33),
            [(16, 16), (32, 16), (16, 0), (0, 0)],
        ),
        (
            HueLightnessSliceModel(chroma=0.05),
            (33, 33),
            [(24, 16), (16, 8), (16, 16), (0, 0), (33, 16)],
        ),
        (
            LightnessChromaSliceModel(hue=1.25),
            (33, 21),
            [(0, 0), (16, 10), (32, 20), (33, 10)],
        ),
    ],
)
def test_renderer_pixels_match_model_at_probe_points(model, size, probes):
    rgba = render_rgba(model, size)

    for x, y in probes:
        selection = model.selection_at_position((x, y), size)
        if selection is None:
            if 0 <= x < size[0] and 0 <= y < size[1]:
                assert rgba[y, x, 3] == 0
            continue

        assert rgba[y, x, 3] == 255
        np.testing.assert_array_equal(rgba[y, x, :3], _quantize8(selection.paint_oklab))


@pytest.mark.parametrize("size", [(64, 64), (200, 120)])
def test_lightness_renderer_preserves_coordinate_semantics_across_sizes(size):
    model = LightnessSliceModel(lightness=0.5)
    rgba = render_rgba(model, size)
    position = model.position_for_intent((0.5, 0.0, 0.0), size)
    x, y = round(position[0]), round(position[1])

    assert rgba[y, x, 3] == 255
    selection = model.selection_at_position((x, y), size)
    assert selection is not None
    np.testing.assert_array_equal(rgba[y, x, :3], _quantize8(selection.paint_oklab))


def test_lightness_chroma_slice_renderer_alpha_marks_per_hue_gamut():
    model = LightnessChromaSliceModel(hue=math.pi / 3.0)
    rgba = render_rgba(model, (101, 101))

    # The left edge (chroma=0) is always in gamut; the right edge sits at the
    # global max chroma which exceeds the per-hue cusp for almost every row.
    assert np.all(rgba[:, 0, 3] == 255)
    assert np.count_nonzero(rgba[..., 3] == 0) > 0
    assert np.count_nonzero(rgba[..., 3] == 255) > 0


def test_lightness_chroma_slice_renders_vivid_blue_gap():
    size = (326, 101)
    y = 55
    x_grid = np.arange(size[0])[None, :]
    y_grid = np.arange(size[1])[:, None]
    for hue in np.deg2rad([264.05, 264.0525, 264.06, 264.10, 264.15, 264.20, 264.25]):
        model = LightnessChromaSliceModel(hue=hue)
        rgba = render_rgba(model, size)
        visible = rgba[..., 3] == 255
        assert np.all(visible[:, 0])
        assert np.all(visible[:, 1:] <= visible[:, :-1])

        selections = [model.selection_at_position((x, y), size) for x in range(size[0])]
        np.testing.assert_array_equal(visible[y], [selection is not None for selection in selections])
        requested_oklab, _ = model.colors_at_positions(x_grid, y_grid, size)
        requested_rgb = color_math.oklab_to_srgb(requested_oklab[visible])
        np.testing.assert_allclose(
            rgba[visible, :3] / 255.0, requested_rgb, atol=0.012, rtol=0.0
        )


def test_vivid_blue_gap_is_selectable_but_hatched_on_chroma_track():
    hue = math.radians(264.0629)
    model = LightnessChromaSliceModel(hue=hue)
    size = (326, 101)
    x, y = 290, 63
    rgba = render_rgba(model, size)
    lightness, _, _ = model.selection_at_position((x, y), size).lch
    track = renderers.render_axis_track(
        renderers.AXIS_C, (lightness, hue), color_math.SRGB_MAX_CHROMA, (size[0], 12)
    )

    assert rgba[y, x, 3] == 255
    assert np.any(track[0, x] != track[4, x])


def test_lightness_chroma_mask_solves_boundary_once_per_row(monkeypatch):
    solve = color_math.max_chroma_for_lh
    solved_lightness = []

    def record_lightness(lightness, hue):
        solved_lightness.extend(np.ravel(lightness))
        return solve(lightness, hue)

    monkeypatch.setattr(color_math, "max_chroma_for_lh", record_lightness)
    width, height = 326, 101
    y, x = np.indices((height, width))
    model = LightnessChromaSliceModel(hue=math.radians(264.0629))
    model.colors_at_positions(x, y, (width, height))

    np.testing.assert_allclose(sorted(solved_lightness), color_math.lr_to_lightness(np.linspace(0, 1, height)))


def test_hue_lightness_slice_renderer_alpha_marks_fixed_chroma_gamut():
    model = HueLightnessSliceModel(chroma=0.15)
    rgba = render_rgba(model, (101, 101))

    assert np.count_nonzero(rgba[..., 3] == 0) > 0
    assert np.count_nonzero(rgba[..., 3] == 255) > 0


def test_axis_track_hue_marks_out_of_gamut_with_checker():
    rgba = renderers.render_axis_track(
        renderers.AXIS_H,
        (0.95, color_math.SRGB_MAX_CHROMA * 0.9),
        color_math.SRGB_MAX_CHROMA,
        (256, 12),
    )

    assert np.any(np.all(rgba[..., :3] == 120, axis=-1))


def test_axis_track_chroma_starts_in_gamut_at_zero_chroma():
    rgba = renderers.render_axis_track(
        renderers.AXIS_C,
        (0.5, 0.0),
        color_math.SRGB_MAX_CHROMA,
        (256, 12),
    )
    left = rgba[:, 0, :3]

    assert not np.any(np.all(left == 120, axis=-1))
    assert not np.any(np.all(left == 200, axis=-1))


def test_axis_track_lightness_extremes_are_out_of_gamut_for_chroma():
    rgba = renderers.render_axis_track(
        renderers.AXIS_L,
        (0.15, 0.0),
        color_math.SRGB_MAX_CHROMA,
        (256, 12),
    )

    light = (200, 200, 200, 255)
    dark = (120, 120, 120, 255)
    assert tuple(rgba[0, 0]) == light
    assert tuple(rgba[4, 0]) == dark
    assert tuple(rgba[0, -1]) == dark
    assert tuple(rgba[4, -1]) == light


def test_axis_track_rejects_unknown_axis():
    with pytest.raises(ValueError, match="unknown axis"):
        renderers.render_axis_track("Q", (0.5, 0.0), color_math.SRGB_MAX_CHROMA, (32, 10))


def test_axis_track_hue_chroma_floor_lifts_neutral_colours():
    flat = renderers.render_axis_track(
        renderers.AXIS_H,
        (0.5, 0.0),
        color_math.SRGB_MAX_CHROMA,
        (64, 8),
    )
    floored = renderers.render_axis_track(
        renderers.AXIS_H,
        (0.5, 0.0),
        color_math.SRGB_MAX_CHROMA,
        (64, 8),
        hue_chroma_floor=0.08,
    )

    assert np.all(flat[..., :3] == flat[0, 0, :3])
    assert len({tuple(floored[0, x, :3]) for x in range(floored.shape[1])}) > 8


def test_axis_track_hue_chroma_floor_preserves_gamut_classification():
    axis = renderers.AXIS_H
    chroma_max = color_math.SRGB_MAX_CHROMA
    size = (256, 12)
    actual = renderers.render_axis_track(axis, (0.98, 0.012), chroma_max, size)
    floored = renderers.render_axis_track(
        axis, (0.98, 0.012), chroma_max, size, hue_chroma_floor=0.08
    )
    at_floor = renderers.render_axis_track(axis, (0.98, 0.08), chroma_max, size)

    # The checker changes shade between these rows, while solid columns do not.
    actual_gaps = np.any(actual[0] != actual[4], axis=-1)
    floored_gaps = np.any(floored[0] != floored[4], axis=-1)
    at_floor_gaps = np.any(at_floor[0] != at_floor[4], axis=-1)
    assert np.count_nonzero(actual_gaps) < np.count_nonzero(at_floor_gaps)
    np.testing.assert_array_equal(floored_gaps, actual_gaps)


def _quantize8(oklab):
    srgb = color_math.clip_srgb(color_math.oklab_to_srgb(oklab))
    return np.rint(srgb * 255.0).astype(np.uint8)
