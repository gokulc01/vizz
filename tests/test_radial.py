"""Deterministic unit tests for Radial / Polar Spectrum mode."""

from __future__ import annotations

import io

import numpy as np

from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views.radial import RadialSpectrumView


def test_radial_spoke_and_peak_hold_decay() -> None:
    view = RadialSpectrumView(width=80, height=24)
    grid = CellGrid(80, 24)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=23)

    impulse = np.full(80, 0.9, dtype=np.float32)
    view.render(grid, impulse, bass=0.7, mid=0.5, treble=0.6, beat_triggered=True, lut=lut)
    assert float(np.mean(view.spoke_lengths)) > 0.85
    peak_at_hit = float(np.mean(view.peak_lengths))
    assert peak_at_hit > 0.85

    silence = np.zeros(80, dtype=np.float32)
    prev = peak_at_hit
    for _ in range(15):
        view.render(grid, silence, bass=0.0, mid=0.0, treble=0.0, beat_triggered=False, lut=lut)
        cur = float(np.mean(view.peak_lengths))
        assert cur < prev
        prev = cur


def test_radial_bounds_and_numerical_safety_under_extreme_input() -> None:
    view = RadialSpectrumView(width=80, height=24)
    grid = CellGrid(80, 24)
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=23)

    extreme = np.full(80, 100.0, dtype=np.float32)
    for _ in range(30):
        view.render(
            grid,
            extreme,
            bass=1.0,
            mid=1.0,
            treble=1.0,
            beat_triggered=True,
            beat_intensity=1.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )

    assert np.all(np.isfinite(view.spoke_lengths))
    assert np.all(np.isfinite(view.peak_lengths))
    assert float(np.max(view.spoke_lengths)) <= 1.0


def test_radial_resize_and_smoke_across_terminal_sizes() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = RadialSpectrumView(width=40, height=12)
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

        bins = np.linspace(0.2, 0.9, w, dtype=np.float32)
        view.render(
            grid,
            bins,
            bass=0.6,
            mid=0.5,
            treble=0.7,
            beat_triggered=False,
            beat_intensity=0.4,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload
