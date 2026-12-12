import os
import statistics
import time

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


CI_PERFORMANCE_BUDGET_MULTIPLIER = 2.0


def _budget(base_seconds: float) -> float:
    if os.environ.get("CI"):
        return base_seconds * CI_PERFORMANCE_BUDGET_MULTIPLIER
    return base_seconds


@pytest.mark.perf
@pytest.mark.parametrize(
    ("cold", "samples", "budget_seconds"),
    [
        pytest.param(False, 21, 0.005, id="warm"),
        pytest.param(True, 7, 0.025, id="cold"),
    ],
)
def test_256_renderers_meet_median_budget(cold, samples, budget_seconds):
    size = (256, 256)
    budget = _budget(budget_seconds)
    cases = [
        LightnessSliceModel(lightness=0.55),
        HueLightnessSliceModel(chroma=0.05),
        LightnessChromaSliceModel(hue=1.25),
    ]

    for model in cases:
        if not cold:
            render_rgba(model, size)
        timings = []
        for _ in range(samples):
            if cold:
                renderers._render_rgba_cached.cache_clear()
                renderers._pixel_grid.cache_clear()
            start = time.perf_counter()
            render_rgba(model, size)
            timings.append(time.perf_counter() - start)

        median = statistics.median(timings)
        assert median <= budget, (
            f"{type(model).__name__} {'cold' if cold else 'warm'} 256px render took {median:.4f}s; "
            f"budget is {budget:.4f}s"
        )


@pytest.mark.perf
@pytest.mark.parametrize(
    "model",
    [LightnessSliceModel(lightness=0.55), HueLightnessSliceModel(chroma=0.05)],
)
def test_vectorized_disk_render_paths_do_not_use_halley_boundary_solver(monkeypatch, model):
    def unexpected_solver(*_args, **_kwargs):
        pytest.fail("disk rasterization called the gamut-boundary solver")

    monkeypatch.setattr(color_math, "max_chroma_for_lh", unexpected_solver)
    y, x = np.indices((32, 32))
    model.colors_at_positions(x, y, (32, 32))
