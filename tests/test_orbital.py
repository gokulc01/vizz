"""Deterministic unit tests for Orbital Harmonics (12-Note Gravity Well) mode."""

from __future__ import annotations

import io

import numpy as np

from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views.orbital import OrbitalHarmonicsView


def test_orbital_stability_over_1200_extreme_frames() -> None:
    view = OrbitalHarmonicsView(width=80, height=24, trail_len=56)
    # 40-step warm-up should populate 40 trail points at init
    assert view.trail_count == 40
    assert np.all(np.isfinite(view.positions))

    grid = CellGrid(80, 24)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=23)
    chroma = np.ones(12, dtype=np.float32)

    for _ in range(1200):
        view.render(
            grid,
            chroma=chroma,
            bass=1.0,
            treble=1.0,
            beat_triggered=True,
            beat_intensity=1.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )

    assert view.trail_count == 56
    assert np.all(np.isfinite(view.positions))
    radii = np.sqrt(np.sum(view.positions * view.positions, axis=1))
    assert float(np.max(radii)) <= 1.26


def test_orbital_chroma_isolation_lights_active_pitch_class() -> None:
    view = OrbitalHarmonicsView(width=80, height=24)
    grid = CellGrid(80, 24)
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=23)

    chroma = np.zeros(12, dtype=np.float32)
    chroma[9] = 1.0  # A

    for _ in range(15):
        view.render(grid, chroma=chroma, bass=0.2, treble=0.2, lut=lut, dt=1.0 / 60.0)

    intensities = view.planet_intensities
    inactive_max = float(np.max(np.delete(intensities, 9)))
    assert float(intensities[9]) > inactive_max + 0.4


def test_orbital_trail_wrap_around_skips_seam() -> None:
    trail_len = 32
    view = OrbitalHarmonicsView(width=60, height=20, trail_len=trail_len)
    grid = CellGrid(60, 20)
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=19)

    for _ in range(50):
        view.render(grid, bass=0.5, treble=0.3, lut=lut, dt=1.0 / 60.0)

    assert view.trail_count == trail_len
    newest_idx = (view.trail_head - 1) % trail_len
    oldest_idx = view.trail_head % trail_len
    pairs = view.iter_trail_indices()

    assert len(pairs) == trail_len - 1
    assert (newest_idx, oldest_idx) not in pairs
    assert pairs[0][0] == oldest_idx
    assert pairs[-1][1] == newest_idx


def test_orbital_resize_and_smoke_across_terminal_sizes() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = OrbitalHarmonicsView(width=40, height=12)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    chroma = np.zeros(12, dtype=np.float32)
    chroma[0] = 0.8
    chroma[4] = 0.6

    for w, h in sizes:
        plot_h = max(1, h - 1)
        lut.rebuild(theme, plot_h)
        grid.resize(w, h)
        grid.clear()
        renderer.invalidate()

        view.render(
            grid,
            chroma=chroma,
            bass=0.6,
            treble=0.5,
            beat_triggered=True,
            beat_intensity=0.8,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload
