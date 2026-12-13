"""Deterministic unit tests for the Moire Wave Interference visualization mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.moire import MoireView


def test_moire_extreme_stability_and_contrast() -> None:
    """Run 320 frames under extreme audio; verify finite bounds and non-degenerate contrast."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = MoireView(width=120, height=39)

    for _ in range(320):
        grid.clear()
        view.render(
            grid,
            bass=1.0,
            mid=1.0,
            treble=1.0,
            beat_triggered=True,
            beat_intensity=1.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
            animate=True,
        )
        assert np.all(np.isfinite(view._accum))
        assert np.all(view._accum >= 0.0)
        assert np.all(view._accum <= 1.0)
        pixels = view._canvas._pixels
        assert np.all((pixels == BG_DEFAULT) | ((pixels >= 0) & (pixels < PALETTE_SIZE)))
        # Non-degenerate contrast: neither all background nor all saturated.
        assert np.any(pixels == BG_DEFAULT)
        assert np.any(pixels >= 0)


def test_moire_audio_reactivity_delta() -> None:
    """Elevated bass/treble + beat_triggered produces a measurable visual delta vs. silence."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)

    silent_view = MoireView(width=120, height=39)
    active_view = MoireView(width=120, height=39)
    silent_grid = CellGrid(120, 40)
    active_grid = CellGrid(120, 40)

    for _ in range(10):
        silent_grid.clear()
        silent_view.render(
            silent_grid,
            bass=0.0,
            mid=0.0,
            treble=0.0,
            beat_triggered=False,
            beat_intensity=0.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
            animate=True,
        )
        active_grid.clear()
        active_view.render(
            active_grid,
            bass=0.95,
            mid=0.75,
            treble=0.90,
            beat_triggered=True,
            beat_intensity=0.95,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
            animate=True,
        )

    assert not np.array_equal(silent_view._canvas._pixels, active_view._canvas._pixels)
    assert not np.array_equal(silent_grid.fg, active_grid.fg)


def test_moire_resize_and_themes_including_rgb_loop() -> None:
    """Render across 40x12, 120x40, 200x50 and static + rgb_loop themes."""
    view = MoireView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    for theme_name in ("cyberpunk", "magma", "phosphor_green", "rgb_loop"):
        _, theme = get_theme(theme_name)
        for w, h in ((40, 12), (120, 40), (200, 50)):
            plot_h = h - 1
            lut = ThemeLUT(theme, height=plot_h)
            lut.update(1.0 / 60.0)
            grid = CellGrid(w, h)
            renderer.invalidate()
            view.render(
                grid,
                bass=0.6,
                mid=0.5,
                treble=0.5,
                beat_triggered=True,
                beat_intensity=0.7,
                lut=lut,
                dt=1.0 / 60.0,
                row_offset=1,
                animate=True,
            )
            payload = renderer.render(grid, lut)
            assert len(payload) > 0
            assert view._x.shape == (plot_h * 2, w)
            assert np.any(grid.chars[1:] != " ")
