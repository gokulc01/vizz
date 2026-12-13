"""Deterministic unit tests for 3D Strange Attractor (Lorenz) mode."""

from __future__ import annotations

import io

import numpy as np

from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views.lorenz import LorenzView


def test_lorenz_rk4_stability_over_1200_extreme_frames() -> None:
    view = LorenzView(width=80, height=24, trail_len=600)
    # Warm-up should populate 100 points at init
    assert view.count == 100
    assert np.all(np.isfinite(view.trail))

    grid = CellGrid(80, 24)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=23)

    for _ in range(1200):
        view.render(
            grid,
            bass=1.0,
            mid=1.0,
            treble=1.0,
            beat_intensity=1.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )

    assert view.count == 600
    assert np.all(np.isfinite(view.trail))
    assert float(np.max(np.abs(view.trail))) < 200.0


def test_lorenz_ring_buffer_wrap_around_skips_seam() -> None:
    trail_len = 200
    view = LorenzView(width=60, height=20, trail_len=trail_len)
    grid = CellGrid(60, 20)
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=19)

    # Render enough frames so circular buffer wraps multiple times
    for _ in range(40):
        view.render(
            grid,
            bass=0.5,
            mid=0.4,
            treble=0.3,
            beat_intensity=0.8,
            lut=lut,
            dt=1.0 / 60.0,
        )

    assert view.count == trail_len
    newest_idx = (view.head - 1) % trail_len
    oldest_idx = view.head % trail_len
    pairs = view.iter_segment_indices()

    assert len(pairs) == trail_len - 1
    assert (newest_idx, oldest_idx) not in pairs
    assert pairs[0][0] == oldest_idx
    assert pairs[-1][1] == newest_idx


def test_lorenz_resize_smoke_and_state_preservation_and_reset() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = LorenzView(width=40, height=12, trail_len=600)
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    for w, h in sizes:
        plot_h = max(1, h - 1)
        lut.rebuild(theme, plot_h)
        grid.resize(w, h)
        grid.clear()
        renderer.invalidate()

        prev_count = view.count
        view.render(
            grid,
            bass=0.6,
            mid=0.5,
            treble=0.7,
            beat_intensity=0.4,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        # State is preserved across terminal resizes
        assert view.count >= prev_count
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload

    view.reset()
    assert view.count == 100
    assert np.all(np.isfinite(view.trail))
