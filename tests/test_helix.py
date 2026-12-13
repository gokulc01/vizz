"""Deterministic unit tests for 3D Double Helix (Stereo DNA) mode."""

from __future__ import annotations

import io

import numpy as np

from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views.helix import DoubleHelixView


def test_helix_stereo_asymmetry_left_vs_right() -> None:
    view = DoubleHelixView(width=80, height=24, num_pairs=44)
    grid = CellGrid(80, 24)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=23)

    # High Left / zero Right
    left_heavy = np.zeros((64, 2), dtype=np.float32)
    left_heavy[:, 0] = 0.9
    view.render(grid, left_heavy, bass=0.3, treble=0.2, beat_intensity=0.0, lut=lut)
    assert float(np.mean(view.strand_a_radii)) > float(np.mean(view.strand_b_radii)) + 0.3

    # Zero Left / high Right
    right_heavy = np.zeros((64, 2), dtype=np.float32)
    right_heavy[:, 1] = 0.9
    view.render(grid, right_heavy, bass=0.3, treble=0.2, beat_intensity=0.0, lut=lut)
    assert float(np.mean(view.strand_b_radii)) > float(np.mean(view.strand_a_radii)) + 0.3


def test_helix_numerical_and_bounds_safety_silence_and_extreme() -> None:
    view = DoubleHelixView(width=60, height=20)
    grid = CellGrid(60, 20)
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=19)

    silence = np.zeros((64, 2), dtype=np.float32)
    view.render(grid, silence, bass=0.0, treble=0.0, beat_intensity=0.0, lut=lut)
    assert np.all(np.isfinite(view.strand_a_radii))
    assert np.all(np.isfinite(view.strand_b_radii))

    extreme = np.full((64, 2), 50.0, dtype=np.float32)
    chroma = np.ones(12, dtype=np.float32)
    view.render(grid, extreme, bass=1.0, treble=1.0, beat_intensity=1.0, chroma=chroma, lut=lut)
    assert np.all(np.isfinite(view.strand_a_radii))
    assert np.all(np.isfinite(view.strand_b_radii))


def test_helix_resize_and_smoke_across_terminal_sizes() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = DoubleHelixView(width=40, height=12)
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

        stereo = np.column_stack(
            [
                np.linspace(0.1, 0.8, w, dtype=np.float32),
                np.linspace(0.8, 0.1, w, dtype=np.float32),
            ]
        )
        view.render(
            grid,
            stereo,
            bass=0.5,
            treble=0.6,
            beat_intensity=0.7,
            chroma=np.arange(12, dtype=np.float32) / 11.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload
