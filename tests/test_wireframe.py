"""Deterministic unit tests for the smoothed 3D Wireframe torus mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.wireframe import WireframeView


def test_wireframe_temporal_smoothness_under_spiky_audio() -> None:
    """Alternating 0/1 spikes produce bounded smooth displacement deltas without snapping."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = WireframeView(width=120, height=39)

    prev_disp: np.ndarray | None = None
    max_step_delta = 0.0
    for i in range(60):
        spike = 1.0 if i % 2 == 0 else 0.0
        grid.clear()
        view.render(
            grid,
            bass=spike,
            mid=spike,
            treble=spike,
            beat_intensity=spike,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
            animate=True,
        )
        curr_disp = view._disp.copy()
        if prev_disp is not None:
            delta = float(np.max(np.abs(curr_disp - prev_disp)))
            max_step_delta = max(max_step_delta, delta)
        prev_disp = curr_disp

    # Raw un-smoothed spikes would jump ~0.70/frame; smoothed envelope stays bounded.
    assert max_step_delta < 0.25

    # Verify sustained loud audio measurably expands displacement vs. silence.
    silent = WireframeView(width=120, height=39)
    loud = WireframeView(width=120, height=39)
    for _ in range(30):
        silent.render(
            grid, bass=0.0, mid=0.0, treble=0.0, beat_intensity=0.0, lut=lut, row_offset=1
        )
        loud.render(
            grid, bass=0.95, mid=0.6, treble=0.8, beat_intensity=0.95, lut=lut, row_offset=1
        )
    assert float(np.mean(loud._disp)) > float(np.mean(silent._disp)) + 0.35


def test_wireframe_extreme_stability_at_3x_speed() -> None:
    """Run 320 frames at 3.0x speed under extreme audio; verify finite bounded outputs."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = WireframeView(width=120, height=39)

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
            dt=3.0 / 60.0,
            row_offset=1,
            animate=True,
        )
        assert np.all(np.isfinite(view._cam_pts))
        assert np.all(np.isfinite(view._disp))
        fg = grid.fg[1:]
        assert np.all((fg == FG_DEFAULT) | ((fg >= 0) & (fg < PALETTE_SIZE)))
        assert np.all(grid.bg[1:] == BG_DEFAULT)


def test_wireframe_resize_and_themes_including_rgb_loop() -> None:
    """Render across 40x12, 120x40, 200x50 and static + rgb_loop themes."""
    view = WireframeView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    for theme_name in ("cyberpunk", "nord", "rgb_loop"):
        _, theme = get_theme(theme_name)
        for w, h in ((40, 12), (120, 40), (200, 50)):
            plot_h = h - 1
            lut = ThemeLUT(theme, height=plot_h)
            lut.update(1.0 / 60.0)
            grid = CellGrid(w, h)
            renderer.invalidate()
            view.render(
                grid,
                bass=0.7,
                mid=0.5,
                treble=0.6,
                beat_intensity=0.8,
                lut=lut,
                dt=1.0 / 60.0,
                row_offset=1,
                animate=True,
            )
            payload = renderer.render(grid, lut)
            assert len(payload) > 0
            assert view._canvas.sub_width == w * 2
            assert view._canvas.sub_height == plot_h * 4
            assert np.any(grid.chars[1:] != " ")
