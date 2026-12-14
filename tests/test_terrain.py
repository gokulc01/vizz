"""Deterministic unit tests for Synthwave Terrain Flyover, math3d clipping, and FPS cycling."""

from __future__ import annotations

import io

import numpy as np

from vizz.config import RuntimeState, VisualMode
from vizz.ui.math3d import project_clipped_segment, project_points
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import ThemeLUT, get_theme
from vizz.ui.views.terrain import SynthwaveTerrainView


def test_terrain_ring_buffer_wrap_around_and_flat_silence_baseline() -> None:
    view = SynthwaveTerrainView(width=40, height=12, rows=6, cols=10)
    grid = CellGrid(40, 12)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=11)

    silence = np.zeros(40, dtype=np.float32)
    for _ in range(15):
        view.render(grid, silence, bass=0.0, treble=0.0, beat_intensity=0.0, lut=lut, dt=0.1)

    assert np.all(np.isfinite(view.heights))
    np.testing.assert_allclose(view.heights, 0.0)
    assert 0.0 <= view.z_frac < 1.0

    # Feed non-zero FFT rows past ring buffer capacity to verify wrap-around & reset
    loud = np.ones(40, dtype=np.float32)
    for _ in range(12):
        view.render(grid, loud, bass=0.8, treble=0.6, beat_intensity=1.0, lut=lut, dt=0.15)
    assert np.all(np.isfinite(view.heights))
    assert float(np.max(view.heights)) > 0.5
    mid = view.heights.shape[1] // 2
    assert 0.15 < float(np.max(view.heights[:, mid])) < float(np.max(view.heights)) * 0.5

    view.reset()
    np.testing.assert_allclose(view.heights, 0.0)
    assert view.z_frac == 0.0


def test_near_plane_clipping_and_extreme_gain_bounds_safety() -> None:
    p_behind = np.array([0.0, -1.0, -0.5], dtype=np.float32)
    p_front = np.array([2.0, -1.0, 2.0], dtype=np.float32)
    seg = project_clipped_segment(
        p_behind, p_front, sub_w=120, sub_h=80, fov_scale=90.0, near_z=0.45
    )
    assert seg is not None
    assert all(isinstance(v, int) for v in seg)

    # Both behind near plane -> None
    assert (
        project_clipped_segment(
            p_behind,
            np.array([1.0, 0.0, 0.1], dtype=np.float32),
            sub_w=120,
            sub_h=80,
            fov_scale=90.0,
            near_z=0.45,
        )
        is None
    )

    # Vectorized projection with z <= near_z produces finite outputs
    pts = np.array([[0.0, 0.0, -2.0], [1.0, 1.0, 0.0], [2.0, -1.0, 5.0]], dtype=np.float32)
    px, py, depth, vis = project_points(pts, sub_w=80, sub_h=40, fov_scale=50.0, near_z=0.45)
    assert np.all(np.isfinite(depth))
    assert list(vis) == [False, False, True]
    assert px.shape == (3,) and py.shape == (3,)

    # Extreme gain/bass spikes must not raise or go out of bounds
    view = SynthwaveTerrainView(width=40, height=12)
    grid = CellGrid(40, 12)
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=11)
    extreme = np.full(40, 50.0, dtype=np.float32)
    view.render(grid, extreme, bass=10.0, treble=10.0, beat_intensity=5.0, lut=lut, dt=0.5)
    assert np.all(np.isfinite(view.heights))
    assert float(np.max(view.heights)) <= 1.0


def test_terrain_resize_and_smoke_across_terminal_sizes() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = SynthwaveTerrainView(width=40, height=12)
    _, theme = get_theme("cyberpunk")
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
            bass=0.7,
            treble=0.5,
            beat_intensity=0.8,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload


def test_fps_cycling_presets() -> None:
    state = RuntimeState()
    assert state.target_fps == 60
    assert state.cycle_fps() == 90
    assert state.cycle_fps() == 15
    assert state.cycle_fps() == 30
    assert state.cycle_fps() == 60
    assert VisualMode.TERRAIN.value == "terrain"


def test_terrain_extended_horizon_depth_and_compact_sun() -> None:
    view = SynthwaveTerrainView(width=120, height=40)
    assert view._far_z >= 18.0
    assert view._rows == 22
    assert view._verts_3d.shape == (22 * 20, 3)

    grid = CellGrid(120, 40)
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    bins = np.zeros(120, dtype=np.float32)

    view.render(
        grid,
        bins,
        bass=0.0,
        treble=0.0,
        beat_intensity=0.0,
        lut=lut,
        dt=1.0 / 60.0,
        row_offset=1,
        animate=True,
    )
    assert np.all(np.isfinite(view._verts_3d))
    # Farthest row should reach near _far_z
    assert float(np.max(view._verts_3d[:, 2])) >= 17.5


def test_terrain_300_frame_extreme_audio_stability() -> None:
    view = SynthwaveTerrainView(width=120, height=40)
    grid = CellGrid(120, 40)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    bins = np.full(120, 1.0, dtype=np.float32)

    for _ in range(300):
        grid.clear()
        view.render(
            grid,
            bins,
            bass=1.0,
            treble=1.0,
            beat_intensity=1.0,
            lut=lut,
            dt=3.0 / 60.0,
            row_offset=1,
            animate=True,
        )
        assert np.all(np.isfinite(view.heights))
        assert np.all(np.isfinite(view._verts_3d))


def test_terrain_resize_and_themes_smoke() -> None:
    sizes = [(40, 12), (120, 40), (200, 50)]
    theme_names = ["cyberpunk", "synthwave", "rgb_loop"]
    view = SynthwaveTerrainView(width=40, height=12)
    grid = CellGrid(40, 12)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    for theme_name in theme_names:
        _, theme = get_theme(theme_name)
        lut = ThemeLUT(theme, height=11)
        for w, h in sizes:
            plot_h = max(1, h - 1)
            lut.rebuild(theme, plot_h)
            lut.update(1.0 / 60.0)
            grid.resize(w, h)
            grid.clear()
            renderer.invalidate()

            bins = np.linspace(0.1, 0.95, w, dtype=np.float32)
            view.render(
                grid,
                bins,
                bass=0.6,
                treble=0.7,
                beat_intensity=0.8,
                lut=lut,
                dt=1.0 / 60.0,
                row_offset=1,
                animate=True,
            )
            payload = renderer.render(grid, lut)
            assert len(payload) > 0
            assert np.all(np.isfinite(view._verts_3d))
