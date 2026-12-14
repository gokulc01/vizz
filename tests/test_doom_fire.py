"""Deterministic unit tests for the upgraded audio-reactive DOOM Fire mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.doom_fire import DoomFireView


def test_doom_fire_dynamic_height_and_silence_cooling() -> None:
    """Loud bass + beats drive tall flames; 120 silent frames cool upper viewport down."""
    _, theme = get_theme("magma")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = DoomFireView(width=120, height=39)
    loud_bins = np.full(120, 0.95, dtype=np.float32)

    for i in range(90):
        grid.clear()
        view.render(
            grid,
            loud_bins,
            lut=lut,
            bass=0.95,
            mid=0.6,
            treble=0.7,
            beat_triggered=(i % 15 == 0),
            beat_intensity=0.9,
            dt=1.0 / 60.0,
            row_offset=1,
            step=True,
        )
    sub_h = view._fire.shape[0]
    upper_loud = float(np.mean(view._fire[: sub_h // 2, :]))
    assert upper_loud > 4.0

    silence = np.zeros(120, dtype=np.float32)
    for _ in range(120):
        grid.clear()
        view.render(
            grid,
            silence,
            lut=lut,
            bass=0.0,
            mid=0.0,
            treble=0.0,
            beat_triggered=False,
            beat_intensity=0.0,
            dt=1.0 / 60.0,
            row_offset=1,
            step=True,
        )
    upper_silent = float(np.mean(view._fire[: sub_h // 2, :]))
    assert upper_silent < 0.5
    assert upper_silent < upper_loud * 0.1


def test_doom_fire_beat_plume_and_sparks_bounds() -> None:
    """Beats + treble spawn multi-row heat and sparks within valid viewport & palette."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = DoomFireView(width=120, height=39)
    bins = np.zeros(120, dtype=np.float32)
    bins[58:62] = 0.95

    view.render(
        grid,
        bins,
        lut=lut,
        bass=0.8,
        mid=0.5,
        treble=0.9,
        beat_triggered=True,
        beat_intensity=1.0,
        dt=1.0 / 60.0,
        row_offset=1,
        step=True,
    )
    # Multi-row plume heats rows above the bottom row.
    assert int(np.max(view._fire[-4, :])) > 10
    alive = view._life > 0.0
    assert np.any(alive)
    assert np.all((view._sx[alive] >= 0.0) & (view._sx[alive] < 120.0))
    assert np.all((view._sy[alive] >= 0.0) & (view._sy[alive] < 78.0))
    pixels = view._canvas._pixels
    assert np.all((pixels == BG_DEFAULT) | ((pixels >= 0) & (pixels < PALETTE_SIZE)))


def test_doom_fire_extreme_stability_at_3x_speed() -> None:
    """Run 320 frames at 3.0x speed under extreme audio; verify finite bounded outputs."""
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = DoomFireView(width=120, height=39)
    bins = np.ones(120, dtype=np.float32)

    for _ in range(320):
        grid.clear()
        view.render(
            grid,
            bins,
            lut=lut,
            bass=1.0,
            mid=1.0,
            treble=1.0,
            beat_triggered=True,
            beat_intensity=1.0,
            dt=3.0 / 60.0,
            row_offset=1,
            step=True,
        )
        assert np.all((view._fire >= 0) & (view._fire < PALETTE_SIZE))
        assert np.all(np.isfinite(view._sx))
        assert np.all(np.isfinite(view._sy))
        pixels = view._canvas._pixels
        assert np.all((pixels == BG_DEFAULT) | ((pixels >= 0) & (pixels < PALETTE_SIZE)))


def test_doom_fire_resize_and_themes_including_rgb_loop() -> None:
    """Render across 40x12, 120x40, 200x50 and static + rgb_loop themes."""
    view = DoomFireView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)
    bins = np.linspace(0.2, 0.9, 200, dtype=np.float32)

    for theme_name in ("cyberpunk", "magma", "rgb_loop"):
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
                lut=lut,
                bass=0.8,
                mid=0.6,
                treble=0.7,
                beat_triggered=True,
                beat_intensity=0.9,
                dt=1.0 / 60.0,
                row_offset=1,
                step=True,
            )
            payload = renderer.render(grid, lut)
            assert len(payload) > 0
            assert view._fire.shape == (plot_h * 2, w)
            assert np.any(grid.chars[1:] != " ")
