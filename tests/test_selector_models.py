import math

import numpy as np
import pytest

from oklab_colour_picker.domain import color_math
from oklab_colour_picker.app.controller import normalize_oklab_for_krita
from oklab_colour_picker.models import (
    LightnessChromaSliceModel,
    HueLightnessSliceModel,
    LightnessSliceModel,
)


@pytest.mark.parametrize(
    ("constructor", "invalid_fields", "coordinate"),
    [
        (LightnessSliceModel, {"lightness": -0.01}, "lightness"),
        (LightnessSliceModel, {"lightness": 1.01}, "lightness"),
        (LightnessSliceModel, {"lightness": math.nan}, "lightness"),
        (LightnessChromaSliceModel, {"hue": math.nan}, "hue"),
        (LightnessChromaSliceModel, {"hue": math.inf}, "hue"),
        (LightnessChromaSliceModel, {"hue": -math.inf}, "hue"),
        (HueLightnessSliceModel, {"chroma": -0.01}, "chroma"),
        (HueLightnessSliceModel, {"chroma": math.nan}, "chroma"),
        (HueLightnessSliceModel, {"chroma": 0.0, "achromatic_indicator_hue": math.nan}, "hue"),
    ],
)
def test_slice_constructors_reject_invalid_coordinates(constructor, invalid_fields, coordinate):
    with pytest.raises(ValueError, match=coordinate):
        constructor(**invalid_fields)


def test_lightness_chroma_model_normalizes_hue():
    model = LightnessChromaSliceModel(hue=math.tau + 0.01)
    assert model.hue == pytest.approx(0.01, abs=1e-12, rel=0)


@pytest.mark.parametrize(
    ("model", "lch", "size"),
    [
        (LightnessSliceModel(lightness=0.5), (0.5, 0.0, 0.0), (1, 1)),
        (LightnessChromaSliceModel(hue=0.0), (0.5, 0.0, 0.0), (1, 100)),
        (HueLightnessSliceModel(chroma=0.05), (0.5, 0.05, 0.0), (100, 1)),
    ],
)
def test_slice_models_reject_degenerate_sizes(model, lch, size):
    assert model.selection_at_position((0, 0), size) is None
    assert model.position_for_intent(lch, size) is None


def test_lightness_slice_maps_center_to_neutral_current_lightness():
    model = LightnessSliceModel(lightness=0.62)

    actual = model.selection_at_position((50.0, 50.0), (101.0, 101.0))

    assert actual.lch == pytest.approx((0.62, 0.0, 0.0))


def test_lightness_slice_radius_maps_to_absolute_chroma():
    model = LightnessSliceModel(lightness=0.5)
    # Halfway from centre to the rim along +x (hue=0). Radius is normalised
    # against color_math.SRGB_MAX_CHROMA, not the per-hue gamut max.
    actual = model.selection_at_position((75.0, 50.0), (101.0, 101.0))

    expected_chroma = 0.5 * color_math.SRGB_MAX_CHROMA
    if expected_chroma > color_math.max_chroma_for_lh(0.5, 0.0):
        assert actual is None
    else:
        assert actual.lch == pytest.approx((0.5, expected_chroma, 0.0))


def test_lightness_slice_renders_transparent_outside_per_hue_gamut():
    # At hue=0 (red-ish) the L=0.5 cusp chroma sits well below
    # color_math.SRGB_MAX_CHROMA, so the rim along +x is outside gamut.
    model = LightnessSliceModel(lightness=0.5)
    assert model.selection_at_position((100.0, 50.0), (101.0, 101.0)) is None


def test_lightness_slice_keeps_in_gamut_pixel_inside_per_hue_leaf():
    model = LightnessSliceModel(lightness=0.5)
    # Blue (hue=3pi/2). Sit inside the gamut leaf at chroma well below cusp.
    chroma = 0.20
    assert chroma < color_math.max_chroma_for_lh(0.5, 3.0 * math.pi / 2.0)

    fraction = chroma / color_math.SRGB_MAX_CHROMA
    # hue=3pi/2 -> atan2(dy,dx) with dy<0, dx=0; dy = center_y - y, so y > center_y.
    y = 50.0 + fraction * 50.0
    actual = model.selection_at_position((50.0, y), (101.0, 101.0))

    assert actual.lch == pytest.approx((0.5, chroma, 3.0 * math.pi / 2.0))


@pytest.mark.parametrize("position", [(-1.0, 50.0), (50.0, -1.0), (101.0, 50.0), (50.0, 101.0), (0.0, 0.0)])
def test_lightness_slice_rejects_outside_square_or_circle(position):
    model = LightnessSliceModel(lightness=0.5)

    assert model.selection_at_position(position, (101.0, 101.0)) is None


def test_lightness_slice_rejects_inverse_outside_gamut_boundary():
    model = LightnessSliceModel(lightness=0.5)
    max_chroma = color_math.max_chroma_for_lh(0.5, 0.0)

    assert model.position_for_intent((0.5, max_chroma * 1.01, 0.0), (101.0, 101.0)) is None


def test_lightness_slice_snap_clamps_to_per_hue_gamut():
    # At hue=0 (red-ish) and L=0.5 the cusp chroma sits well below
    # color_math.SRGB_MAX_CHROMA, so the rim along +x is past the leaf.
    model = LightnessSliceModel(lightness=0.5)
    snapped = model.snapped_selector_selection_at_position((100.0, 50.0), (101.0, 101.0))

    assert snapped is not None
    lightness, chroma, hue = snapped.lch
    np.testing.assert_allclose(lightness, 0.5, atol=1e-12)
    np.testing.assert_allclose(hue % math.tau, 0.0, atol=1e-9)
    np.testing.assert_allclose(chroma, color_math.max_chroma_for_lh(0.5, 0.0), atol=1e-9)


def test_lightness_slice_snap_returns_in_gamut_position_unchanged():
    model = LightnessSliceModel(lightness=0.55)
    position = (60.0, 45.0)
    expected = model.selection_at_position(position, (101.0, 101.0))
    assert expected is not None

    snapped = model.snapped_selector_selection_at_position(position, (101.0, 101.0))
    assert snapped == expected


@pytest.mark.parametrize("position", [(-1.0, 50.0), (50.0, 101.0), (0.0, 0.0)])
def test_lightness_slice_snap_projects_outside_positions_to_disk(position):
    model = LightnessSliceModel(lightness=0.5)
    snapped = model.snapped_selector_selection_at_position(position, (101.0, 101.0))

    assert snapped is not None
    assert model.position_for_intent(snapped.lch, (101.0, 101.0)) is not None


@pytest.mark.parametrize("position", [(60.0, 45.0), (40.0, 50.0), (50.0, 60.0)])
def test_lightness_slice_round_trips_position_and_color(position):
    # Positions chosen to sit well inside the L=0.55 gamut leaf for any hue,
    # so round-tripping doesn't depend on per-hue cusp variation.
    model = LightnessSliceModel(lightness=0.55)

    selection = model.selection_at_position(position, (101.0, 101.0))
    assert selection is not None
    actual = model.position_for_intent(selection.lch, (101.0, 101.0))

    np.testing.assert_allclose(actual, position, atol=1e-9)


def test_lightness_chart_chroma_max_envelopes_srgb_cusp():
    # Hardcoded chart extent must stay above the largest sRGB cusp chroma so
    # the entire gamut leaf remains addressable on the picker.
    hues = np.linspace(0.0, math.tau, 4096, endpoint=False)
    _, chroma_cusp = color_math.find_cusp(np.cos(hues), np.sin(hues))
    assert color_math.SRGB_MAX_CHROMA >= float(np.max(chroma_cusp))


@pytest.mark.parametrize(
    "model",
    [
        LightnessSliceModel(lightness=0.55),
        HueLightnessSliceModel(chroma=0.05),
        LightnessChromaSliceModel(hue=1.25),
    ],
)
@pytest.mark.parametrize(
    "size",
    [
        (33, 33),
        (48, 32),
        # Fixed-seed, non-square sizes harden the strict mask parity check
        # without making collection depend on runtime randomness.
        (58, 71),
        (50, 34),
    ],
)
def test_vectorized_selector_valid_masks_match_scalar_picker_semantics(model, size):
    y, x = np.indices((size[1], size[0]), dtype=float)

    _, actual = model.colors_at_positions(x, y, size)
    expected = np.zeros((size[1], size[0]), dtype=bool)
    for row in range(size[1]):
        for column in range(size[0]):
            expected[row, column] = model.selection_at_position((column, row), size) is not None

    np.testing.assert_array_equal(actual, expected)


def test_lightness_chroma_slice_maps_x_to_absolute_chroma():
    model = LightnessChromaSliceModel(hue=1.25)

    actual = model.selection_at_position((25.0, 25.0), (101.0, 101.0))

    lightness = color_math.lr_to_lightness(0.75)
    chroma = 0.25 * color_math.SRGB_MAX_CHROMA
    assert actual.lch == pytest.approx((lightness, chroma, 1.25))


def test_lightness_chroma_slice_batch_lookup_accepts_scalar_coordinates():
    model = LightnessChromaSliceModel(hue=0.0)
    size = (101, 101)

    colour, valid = model.colors_at_positions(0, 50, size)

    assert colour.shape == (3,)
    assert np.shape(valid) == ()
    assert valid
    selection = model.selection_at_position((0, 50), size)
    np.testing.assert_allclose(colour, selection.paint_oklab)


def test_lightness_chroma_slice_clamps_batch_rows_outside_the_picker():
    model = LightnessChromaSliceModel(hue=0.0)

    colours, valid = model.colors_at_positions(0, [-1, 50, 103], (101, 101))

    np.testing.assert_array_equal(valid, [False, True, False])
    np.testing.assert_allclose(colours[[0, 2]], [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def test_lightness_chroma_slice_rejects_position_outside_per_hue_gamut():
    model = LightnessChromaSliceModel(hue=0.0)
    # Hue 0 (red) cusp chroma is well below color_math.SRGB_MAX_CHROMA, so the right
    # edge at mid-lightness lies outside the achievable per-hue gamut.
    assert model.selection_at_position((100.0, 50.0), (101.0, 101.0)) is None


def test_lightness_chroma_slice_snap_clamps_to_gamut_leaf():
    model = LightnessChromaSliceModel(hue=0.0)
    snapped = model.snapped_selector_selection_at_position((100.0, 50.0), (101.0, 101.0))

    assert snapped is not None
    lightness, chroma, hue = snapped.lch
    mid_lightness = color_math.lr_to_lightness(0.5)
    np.testing.assert_allclose(lightness, mid_lightness, atol=1e-12)
    np.testing.assert_allclose(hue, 0.0, atol=1e-12)
    np.testing.assert_allclose(chroma, color_math.max_chroma_for_lh(mid_lightness, 0.0), atol=1e-9)


def test_lightness_chroma_slice_snap_projects_outside_rect_to_edge():
    model = LightnessChromaSliceModel(hue=1.0)
    snapped = model.snapped_selector_selection_at_position((-20.0, 50.0), (101.0, 101.0))

    expected = model.selection_at_position((0.0, 50.0), (101.0, 101.0))
    assert expected is not None
    assert snapped == expected


def test_lightness_chroma_slice_achromatic_endpoints_only_at_left_edge():
    model = LightnessChromaSliceModel(hue=0.0)

    np.testing.assert_allclose(model.selection_at_position((0.0, 0.0), (101.0, 101.0)).paint_oklab, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(model.selection_at_position((0.0, 100.0), (101.0, 101.0)).paint_oklab, [0.0, 0.0, 0.0], atol=1e-12)
    # Off the L=0/L=1 axis chroma must vanish, so positive x is out of gamut.
    assert model.selection_at_position((50.0, 0.0), (101.0, 101.0)) is None
    assert model.selection_at_position((50.0, 100.0), (101.0, 101.0)) is None


@pytest.mark.parametrize(("color", "expected"), [([1.0, 0.0, 0.0], (0.0, 0.0)), ([0.0, 0.0, 0.0], (0.0, 100.0))])
def test_lightness_chroma_slice_inverse_collapses_achromatic_endpoint_rows_to_left_edge(color, expected):
    model = LightnessChromaSliceModel(hue=0.0)

    np.testing.assert_allclose(model.position_for_intent(color_math.oklab_to_oklch(color), (101.0, 101.0)), expected, atol=1e-12)


def test_lightness_chroma_slice_rejects_out_of_bounds_positions():
    model = LightnessChromaSliceModel(hue=0.0)

    assert model.selection_at_position((101.0, 50.0), (101.0, 101.0)) is None
    assert model.selection_at_position((50.0, -1.0), (101.0, 101.0)) is None


@pytest.mark.parametrize("position", [(0.0, 50.0), (15.0, 20.0), (10.0, 75.0)])
def test_lightness_chroma_slice_round_trips_position_and_color(position):
    model = LightnessChromaSliceModel(hue=2.0)

    selection = model.selection_at_position(position, (101.0, 101.0))
    assert selection is not None
    actual = model.position_for_intent(selection.lch, (101.0, 101.0))

    np.testing.assert_allclose(actual, position, atol=1e-9)


@pytest.mark.parametrize(
    "lch",
    [
        pytest.param((0.5, 0.05, math.pi / 2), id="other-hue"),
        pytest.param((0.5, 0.05, math.pi), id="opposite-hue"),
        pytest.param((1.5, 0.0, 0.0), id="lightness-above-range"),
    ],
)
def test_lightness_chroma_slice_has_no_position_for_colour_outside_slice(lch):
    assert LightnessChromaSliceModel(hue=0.0).position_for_intent(lch, (101, 101)) is None


def test_lightness_chroma_slice_accepts_near_neutral_round_trip_without_hue_sensitivity():
    model = LightnessChromaSliceModel(hue=1.75)
    color = color_math.oklch_to_oklab([color_math.lr_to_lightness(0.5), 1e-12, model.hue])

    np.testing.assert_allclose(model.position_for_intent(color_math.oklab_to_oklch(color), (101.0, 101.0)), (0.0, 50.0), atol=1e-9)


def test_hue_lightness_slice_maps_angle_to_hue_and_radius_to_lightness():
    chroma = 0.05
    model = HueLightnessSliceModel(chroma=chroma)

    actual = model.selection_at_position((50.0, 25.0), (101.0, 101.0))

    assert actual.lch == pytest.approx((color_math.lr_to_lightness(0.5), chroma, math.pi / 2.0))


@pytest.mark.parametrize(
    ("model", "position"),
    [
        pytest.param(LightnessChromaSliceModel(hue=0.0), (0.0, 50.0), id="lightness-chroma"),
        pytest.param(HueLightnessSliceModel(chroma=0.0), (75.0, 50.0), id="hue-lightness"),
    ],
)
def test_lightness_axis_midpoint_picks_perceptual_mid_grey(model, position):
    selection = model.selection_at_position(position, (101.0, 101.0))

    assert tuple(color_math.oklab_to_srgb8(selection.paint_oklab)) == (119, 119, 119)


def test_hue_lightness_slice_maps_center_to_white_and_rim_to_black():
    model = HueLightnessSliceModel(chroma=0.0)

    np.testing.assert_allclose(model.selection_at_position((50.0, 50.0), (101.0, 101.0)).paint_oklab, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(model.selection_at_position((100.0, 50.0), (101.0, 101.0)).paint_oklab, [0.0, 0.0, 0.0], atol=1e-12)


def test_hue_lightness_slice_selection_keeps_achromatic_click_hue():
    model = HueLightnessSliceModel(chroma=0.0)

    selection = model.selection_at_position((50.0, 20.0), (101.0, 101.0))

    assert selection is not None
    lightness = color_math.lr_to_lightness(0.4)
    assert selection.lch == pytest.approx((lightness, 0.0, math.pi / 2.0))
    np.testing.assert_allclose(selection.paint_oklab, [lightness, 0.0, 0.0], atol=1e-12)


def test_hue_lightness_slice_rejects_position_outside_per_lightness_hue_gamut():
    model = HueLightnessSliceModel(chroma=0.2)

    assert model.selection_at_position((50.0, 50.0), (101.0, 101.0)) is None


def test_hue_lightness_slice_snap_finds_nearest_valid_lightness_on_spoke():
    model = HueLightnessSliceModel(chroma=0.2)
    snapped = model.snapped_selector_selection_at_position((50.0, 50.0), (101.0, 101.0))

    assert snapped is not None
    assert model.position_for_intent(snapped.lch, (101.0, 101.0)) is not None


def test_hue_lightness_slice_snap_projects_outside_circle_to_rim_angle():
    model = HueLightnessSliceModel(chroma=0.0)
    snapped = model.snapped_selector_selection_at_position((150.0, 50.0), (101.0, 101.0))

    expected = model.selection_at_position((100.0, 50.0), (101.0, 101.0))
    assert expected is not None
    assert snapped == expected


def test_hue_lightness_slice_accepts_achromatic_full_lightness_range():
    model = HueLightnessSliceModel(chroma=0.0)

    np.testing.assert_allclose(model.selection_at_position((50.0, 50.0), (101.0, 101.0)).paint_oklab, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(model.selection_at_position((50.0, 0.0), (101.0, 101.0)).paint_oklab, [0.0, 0.0, 0.0], atol=1e-12)


def test_hue_lightness_slice_accepts_normalized_achromatic_colour():
    model = HueLightnessSliceModel(chroma=0.0)
    colour = normalize_oklab_for_krita(color_math.oklch_to_oklab([0.5, 0.0, 0.0]))

    assert model.geometric_position_for_intent(color_math.oklab_to_oklch(colour), (101.0, 101.0)) is not None


@pytest.mark.parametrize("hue_offset", [0.0, math.tau], ids=["canonical", "wrapped"])
def test_hue_lightness_slice_achromatic_indicator_can_use_explicit_hue(hue_offset):
    hue = math.radians(210.0)
    model = HueLightnessSliceModel(chroma=0.0, achromatic_indicator_hue=hue + hue_offset)
    colour = color_math.oklch_to_oklab([color_math.lr_to_lightness(0.5), 0.0, 0.0])

    assert model.position_for_intent(color_math.oklab_to_oklch(colour), (121.0, 121.0)) == pytest.approx(
        (
            60.0 + 30.0 * math.cos(hue),
            60.0 - 30.0 * math.sin(hue),
        )
    )


def test_hue_lightness_slice_rejects_out_of_bounds_positions():
    model = HueLightnessSliceModel(chroma=0.05)

    assert model.selection_at_position((101.0, 50.0), (101.0, 101.0)) is None
    assert model.selection_at_position((50.0, -1.0), (101.0, 101.0)) is None
    assert model.selection_at_position((0.0, 0.0), (101.0, 101.0)) is None


@pytest.mark.parametrize("position", [(65.0, 50.0), (50.0, 25.0), (35.0, 50.0)])
def test_hue_lightness_slice_round_trips_position_and_color(position):
    chroma = 0.03
    model = HueLightnessSliceModel(chroma=chroma)

    selection = model.selection_at_position(position, (101.0, 101.0))
    assert selection is not None
    actual = model.position_for_intent(selection.lch, (101.0, 101.0))

    np.testing.assert_allclose(actual, position, atol=1e-9)


def test_hue_lightness_slice_rejects_color_with_mismatched_chroma():
    model = HueLightnessSliceModel(chroma=0.05)
    color = color_math.oklch_to_oklab([0.5, 0.06, math.pi / 2.0])

    assert model.position_for_intent(color_math.oklab_to_oklch(color), (101.0, 101.0)) is None


def test_lightness_slice_geometric_position_anchors_out_of_gamut_chroma():
    model = LightnessSliceModel(lightness=0.5)
    lch = color_math.oklab_to_oklch(color_math.oklch_to_oklab([0.5, color_math.SRGB_MAX_CHROMA, 0.0]))
    rim_at_hue_zero = (100.0, 50.0)

    assert model.position_for_intent(lch, (101.0, 101.0)) is None
    np.testing.assert_allclose(
        model.geometric_position_for_intent(lch, (101.0, 101.0)), rim_at_hue_zero, atol=1e-9
    )


def test_lightness_chroma_slice_geometric_position_anchors_out_of_gamut_chroma():
    model = LightnessChromaSliceModel(hue=0.0)
    mid_lightness = color_math.lr_to_lightness(0.5)
    lch = color_math.oklab_to_oklch(color_math.oklch_to_oklab([mid_lightness, color_math.SRGB_MAX_CHROMA, 0.0]))
    full_chroma_mid_lightness = (100.0, 50.0)

    assert model.position_for_intent(lch, (101.0, 101.0)) is None
    np.testing.assert_allclose(
        model.geometric_position_for_intent(lch, (101.0, 101.0)), full_chroma_mid_lightness, atol=1e-9
    )


def test_lightness_slice_geometric_position_vanishes_beyond_srgb_max_chroma():
    model = LightnessSliceModel(lightness=0.5)
    lch = color_math.oklab_to_oklch(color_math.oklch_to_oklab([0.5, color_math.SRGB_MAX_CHROMA * 1.5, 0.0]))
    assert model.geometric_position_for_intent(lch, (101.0, 101.0)) is None


def test_lightness_slice_geometric_position_rejects_mismatched_lightness():
    model = LightnessSliceModel(lightness=0.5)
    off_slice = color_math.oklab_to_oklch(color_math.oklch_to_oklab([0.2, 0.05, 0.0]))
    assert model.geometric_position_for_intent(off_slice, (101.0, 101.0)) is None


def test_hue_lightness_slice_geometric_position_rejects_mismatched_chroma():
    model = HueLightnessSliceModel(chroma=0.05)
    off_slice = color_math.oklab_to_oklch(color_math.oklch_to_oklab([0.5, 0.10, 0.0]))
    assert model.geometric_position_for_intent(off_slice, (101.0, 101.0)) is None


def test_lightness_chroma_slice_geometric_position_rejects_mismatched_hue():
    model = LightnessChromaSliceModel(hue=0.0)
    off_slice = color_math.oklab_to_oklch(color_math.oklch_to_oklab([0.5, 0.05, math.pi / 2.0]))
    assert model.geometric_position_for_intent(off_slice, (101.0, 101.0)) is None


# -- project_onto_slice: the always-on-plane fallback landing --------------

_HUE = math.radians(95.0)
_IN_GAMUT_PROJECTION_CASES = (
    pytest.param(
        LightnessSliceModel(lightness=0.5),
        (0.5, 0.05, _HUE),
        id="lightness-slice",
    ),
    pytest.param(
        HueLightnessSliceModel(chroma=0.12),
        (0.9, 0.12, _HUE),
        id="hue-lightness-slice",
    ),
    pytest.param(
        LightnessChromaSliceModel(hue=_HUE),
        (0.5, 0.05, _HUE),
        id="lightness-chroma-slice",
    ),
)


@pytest.mark.parametrize("model, in_gamut_lch", _IN_GAMUT_PROJECTION_CASES)
def test_project_onto_slice_is_identity_for_in_gamut_colour(model, in_gamut_lch):
    assert model.position_for_intent(in_gamut_lch, (101.0, 101.0)) is not None

    resolved = model.project_onto_slice(in_gamut_lch)

    assert resolved == pytest.approx(in_gamut_lch)


def test_hue_lightness_projection_magnets_an_unreachable_hue_onto_the_disk():
    # 213.8deg is the lowest-cusp hue; a fixed chroma of 0.20 cannot be reached
    # there at any lightness, so the projection magnets to a neighbouring hue
    # rather than falling off the disk.
    chroma = 0.20
    hue = math.radians(213.8)
    model = HueLightnessSliceModel(chroma=chroma)

    resolved = model.project_onto_slice((0.5, chroma, hue))

    assert resolved is not None
    assert resolved[1] == pytest.approx(chroma)        # stayed on this disk
    assert resolved[2] != pytest.approx(hue)           # hue was magnetted
    assert model.position_for_intent(resolved, (101.0, 101.0)) is not None
