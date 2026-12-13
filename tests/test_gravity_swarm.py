"""Deterministic unit tests for the Spectral Gravity Swarm visualization mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.gravity_swarm import GravitySwarmView


def test_gravity_swarm_static_wells() -> None:
    """Advance 120 frames and verify both well X and Y remain strictly static."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = GravitySwarmView(width=120, height=39)

    x_init = view.well_x.copy()
    y_init = view.well_y.copy()
    bins = np.full(120, 0.4, dtype=np.float32)

    for _ in range(120):
        view.render(grid, bins, lut=lut, dt=1.0 / 60.0, row_offset=1, animate=True)
        assert np.array_equal(view.well_x, x_init)
        assert np.array_equal(view.well_y, y_init)


def test_gravity_swarm_fft_mass_attraction_left_vs_right() -> None:
    """Energy in band 0 pulls particles left; energy in band 7 pulls particles right."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)

    left_view = GravitySwarmView(width=120, height=39, seed=99)
    right_view = GravitySwarmView(width=120, height=39, seed=99)

    left_bins = np.zeros(120, dtype=np.float32)
    left_bins[:15] = 1.0
    right_bins = np.zeros(120, dtype=np.float32)
    right_bins[105:] = 1.0

    for _ in range(90):
        left_view.render(grid, left_bins, lut=lut, dt=1.0 / 60.0, row_offset=1, animate=True)
        right_view.render(grid, right_bins, lut=lut, dt=1.0 / 60.0, row_offset=1, animate=True)

    assert int(np.sum(left_view.well_mass > 0.0)) == 1
    assert int(np.sum(right_view.well_mass > 0.0)) == 1
    assert float(left_view.well_mass[0]) > 0.0 and float(left_view.well_mass[7]) == 0.0
    assert float(right_view.well_mass[7]) > 0.0 and float(right_view.well_mass[0]) == 0.0
    assert float(np.mean(left_view._px)) < float(np.mean(right_view._px))


def test_gravity_swarm_extreme_stability_at_3x_speed() -> None:
    """Run 320 frames at speed=3.0 under extreme audio; verify finite bounded state."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = GravitySwarmView(width=120, height=39)
    bins = np.ones(120, dtype=np.float32)

    for _ in range(320):
        grid.clear()
        view.render(
            grid,
            bins,
            bass=1.0,
            beat_triggered=True,
            beat_intensity=1.0,
            lut=lut,
            dt=3.0 / 60.0,
            row_offset=1,
            animate=True,
        )
        assert np.all(np.isfinite(view._px))
        assert np.all(np.isfinite(view._py))
        assert np.all(np.isfinite(view._vx))
        assert np.all(np.isfinite(view._vy))
        assert np.all(np.abs(view._px) <= 1.0)
        assert np.all(np.abs(view._py) <= 1.0)
        fg = grid.fg[1:]
        assert np.all((fg == FG_DEFAULT) | ((fg >= 0) & (fg < PALETTE_SIZE)))
        assert np.all(grid.bg[1:] == BG_DEFAULT)


def test_gravity_swarm_resize_and_themes_including_rgb_loop() -> None:
    """Render across 40x12, 120x40, 200x50 and static + rgb_loop themes."""
    view = GravitySwarmView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)
    bins = np.linspace(0.2, 0.9, 200, dtype=np.float32)

    for theme_name in ("cyberpunk", "aurora", "rgb_loop"):
        _, theme = get_theme(theme_name)
        for w, h in ((40, 12), (120, 40), (200, 50)):
            plot_h = h - 1
            lut = ThemeLUT(theme, height=plot_h)
            lut.update(1.0 / 60.0)
            grid = CellGrid(w, h)
            renderer.invalidate()
            view.render(
                grid,
                bins[:w],
                bass=0.6,
                beat_triggered=True,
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


def test_gravity_swarm_anti_collapse_dispersion_600_frames() -> None:
    """Run 600 frames under steady audio and silence; verify particles stay dispersed."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)

    for label, bins in (
        ("steady", np.full(120, 0.75, dtype=np.float32)),
        ("silence", np.zeros(120, dtype=np.float32)),
    ):
        view = GravitySwarmView(width=120, height=39, seed=1234)
        for _ in range(600):
            grid.clear()
            view.render(grid, bins, lut=lut, dt=1.0 / 60.0, row_offset=1, animate=True)

        std_x = float(np.std(view._px))
        std_y = float(np.std(view._py))
        unique_cells = int(np.sum(view._canvas._masks != 0))
        assert np.all(np.isfinite(view._px))
        assert np.all(np.isfinite(view._py))
        assert std_x > 0.25, f"{label}: std_x collapsed to {std_x}"
        assert std_y > 0.20, f"{label}: std_y collapsed to {std_y}"
        assert unique_cells > 250, f"{label}: collapsed to {unique_cells} Braille cells"
