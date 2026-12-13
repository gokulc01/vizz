"""Deterministic unit tests for the Polar Kaleidoscope visualization mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.kaleidoscope import KaleidoscopeView


def test_kaleidoscope_symmetry_and_extreme_stability() -> None:
    """Run 320 frames under extreme audio; verify finite state, bounds, and fold choices."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = KaleidoscopeView(width=120, height=39)
    observed_folds: set[int] = set()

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
        observed_folds.add(view.symmetry_folds)
        assert np.all(np.isfinite(view._pattern))
        assert np.all(view._pattern >= 0.0)
        assert np.all(view._pattern <= 1.0)
        pixels = view._canvas._pixels
        assert np.all((pixels == BG_DEFAULT) | ((pixels >= 0) & (pixels < PALETTE_SIZE)))

    assert observed_folds.issubset({6, 8, 10, 12})
    assert len(observed_folds) >= 2


def test_kaleidoscope_audio_reactivity_delta() -> None:
    """Elevated bass + beat_triggered produces a measurable visual delta vs. silence."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)

    silent_view = KaleidoscopeView(width=120, height=39)
    active_view = KaleidoscopeView(width=120, height=39)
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
            treble=0.85,
            beat_triggered=True,
            beat_intensity=0.95,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
            animate=True,
        )

    assert not np.array_equal(silent_view._canvas._pixels, active_view._canvas._pixels)
    assert not np.array_equal(silent_grid.fg, active_grid.fg)


def test_kaleidoscope_resize_and_themes_smoke() -> None:
    """Render across 40x12, 120x40, 200x50 and multiple themes with valid ANSI output."""
    view = KaleidoscopeView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    for theme_name in ("cyberpunk", "synthwave", "magma", "phosphor_green"):
        _, theme = get_theme(theme_name)
        for w, h in ((40, 12), (120, 40), (200, 50)):
            plot_h = h - 1
            lut = ThemeLUT(theme, height=plot_h)
            grid = CellGrid(w, h)
            renderer.invalidate()
            view.render(
                grid,
                bass=0.6,
                mid=0.5,
                treble=0.4,
                beat_triggered=True,
                beat_intensity=0.7,
                lut=lut,
                dt=1.0 / 60.0,
                row_offset=1,
                animate=True,
            )
            payload = renderer.render(grid, lut)
            assert len(payload) > 0
            assert view._r.shape == (plot_h * 2, w)
            assert np.any(grid.chars[1:] != " ")
