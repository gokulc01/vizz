"""Deterministic unit tests for the 3D Circular Ripple-Physics Mesh Grid mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.math3d import project_points
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.mesh_grid import MeshGridView


def test_mesh_grid_circular_geometry() -> None:
    """Verify tilted rectangular grid topology, perspective narrowing, and viewport coverage."""
    n_rows, n_cols = 44, 68
    view = MeshGridView(width=120, height=39, n_rows=n_rows, n_cols=n_cols)
    expected_edges = n_rows * (n_cols - 1) + (n_rows - 1) * n_cols
    assert view.edge_count == expected_edges

    sub_w, sub_h = view._canvas.sub_width, view._canvas.sub_height
    fov_scale = min(sub_w, sub_h * 1.15) * 1.18
    px, py, _, vis = project_points(
        view._base_cam,
        sub_w=sub_w,
        sub_h=sub_h,
        fov_scale=fov_scale,
        near_z=0.5,
        far_z=12.5,
        center_y_frac=0.50,
    )
    assert np.all(vis)
    px_g = px.reshape(n_rows, n_cols)
    top_width = int(px_g[0, -1] - px_g[0, 0])
    bottom_width = int(px_g[-1, -1] - px_g[-1, 0])
    assert top_width < bottom_width
    assert int(px.min()) <= 0 and int(px.max()) >= sub_w - 1
    assert int(py.min()) <= 0 and int(py.max()) >= sub_h - 1


def test_mesh_grid_center_to_edge_outward_flow_and_fast_settling() -> None:
    """Single center beat flows radially outward and lingers smoothly in silence."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = MeshGridView(width=120, height=39)
    view.reset()

    # Frame 0..5: trigger single beat impulse at center and let the 6-frame pulse peak.
    view.render(
        grid,
        bass=0.9,
        mid=0.0,
        treble=0.0,
        beat_triggered=True,
        beat_intensity=1.0,
        lut=lut,
        dt=1.0 / 60.0,
        row_offset=1,
        animate=True,
    )
    outer_start = float(np.max(np.abs(view._u_curr[10:18])))
    assert float(np.argmax(np.abs(view._u_curr))) <= 2

    for _ in range(5):
        view.render(
            grid,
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
    peak_initial = float(np.max(np.abs(view._u_curr)))

    # Step silently for 36 frames: wave crest moves outward to outer rings.
    for _ in range(36):
        view.render(
            grid,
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
    outer_after = float(np.max(np.abs(view._u_curr[10:18])))
    assert outer_after > outer_start + 0.12

    # Step silently up to frame 180 (3.0 s @ 60 FPS): slow idle damping lets ring linger & decay.
    for _ in range(139):
        view.render(
            grid,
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
    peak_settled = float(np.max(np.abs(view._u_curr)))
    assert peak_settled < peak_initial * 0.40


def test_mesh_grid_pde_stability_over_500_extreme_frames() -> None:
    """Run 520 frames under extreme audio; verify finite, bounded PDE heights & screen cells."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = MeshGridView(width=120, height=39)

    for _ in range(520):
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
        assert np.all(np.isfinite(view._u_curr))
        assert np.all(np.abs(view._u_curr) <= 1.6001)
        fg = grid.fg[1:]
        assert np.all((fg == FG_DEFAULT) | ((fg >= 0) & (fg < PALETTE_SIZE)))
        assert np.all(grid.bg[1:] == BG_DEFAULT)


def test_mesh_grid_resize_and_themes_including_rgb_loop() -> None:
    """Render across 40x12, 120x40, 200x50 and static + rgb_loop themes."""
    view = MeshGridView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    for theme_name in ("cyberpunk", "nord", "magma", "rgb_loop"):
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
            assert view._canvas.sub_width == w * 2
            assert view._canvas.sub_height == plot_h * 4
            assert np.any(grid.chars[1:] != " ")


def test_mesh_grid_minimum_travel_time_and_stationary_plane() -> None:
    """Ripple takes >= 500 ms to reach outer edge and plane X/Z stays stationary."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = MeshGridView(width=120, height=39)

    x_init = view._verts_3d[:, 0].copy()
    y_init = view._verts_3d[:, 1].copy()

    nr = view._n_rings
    idx_75 = round(0.75 * nr)
    idx_90 = round(0.90 * nr)
    hist: list[np.ndarray] = []

    for f in range(120):
        view.render(
            grid,
            bass=0.9 if f == 0 else 0.0,
            mid=0.8,
            treble=0.6,
            beat_triggered=(f == 0),
            beat_intensity=0.9,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        hist.append(view._u_curr.copy())

    # Non-spinning plane: horizontal X/Y base coordinates never rotate
    assert np.array_equal(view._verts_3d[:, 0], x_init)
    assert np.array_equal(view._verts_3d[:, 1], y_init)

    arr = np.array(hist)
    peak_75 = int(np.argmax(arr[:, idx_75]))
    peak_90 = int(np.argmax(arr[:, idx_90]))
    assert peak_75 > 24  # > 400 ms at 60 FPS
    assert peak_90 >= 30  # >= 500 ms at 60 FPS


def test_mesh_grid_extreme_speed_02x_3x_stress() -> None:
    """Run 320 frames under extreme sustained audio at 0.2x and 3.0x speed."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)

    for speed in (0.2, 3.0):
        v_stress = MeshGridView(width=120, height=39)
        dt = speed / 60.0
        for _ in range(320):
            grid.clear()
            v_stress.render(
                grid,
                bass=1.0,
                mid=1.0,
                treble=1.0,
                beat_triggered=True,
                beat_intensity=1.0,
                lut=lut,
                dt=dt,
                row_offset=1,
                animate=True,
            )
            assert np.all(np.isfinite(v_stress._u_curr))
            assert np.all(np.isfinite(v_stress._verts_3d))

    assert np.all((lut.lut_256 >= 0) & (lut.lut_256 <= 255))
    assert np.all((lut.palette_rgb_vals >= 0) & (lut.palette_rgb_vals <= 255))

    small_grid = CellGrid(40, 12)
    small_lut = ThemeLUT(theme, height=11)
    v_stress.render(small_grid, bass=0.5, mid=0.5, treble=0.5, lut=small_lut, row_offset=1)
    assert np.all(np.isfinite(v_stress._verts_3d))


def test_mesh_grid_multi_ring_pinch_off_and_dual_regime_damping() -> None:
    """Two consecutive beats produce two distinct crests with a trough between them."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = MeshGridView(width=120, height=39)

    for f in range(29):
        view.render(
            grid,
            bass=0.9 if f in (0, 22) else 0.0,
            beat_triggered=(f in (0, 22)),
            beat_intensity=0.9,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )

    u = view._u_curr
    # Center snaps back quickly after the f=22 beat instead of staying pinned positive
    assert abs(float(u[0])) < 0.25
    # Two distinct positive crests (inner ring 2..5 and outer ring 11..15) separated by a trough
    inner_peak = float(np.max(u[2:6]))
    trough_min = float(np.min(u[6:11]))
    outer_peak = float(np.max(u[11:16]))
    assert inner_peak > 0.20
    assert outer_peak > 0.12
    assert trough_min < min(inner_peak, outer_peak) - 0.10

    # Active push_activity decays rapidly in silence; traveling wave lingers slowly in interior
    view_decay = MeshGridView(width=120, height=39)
    for f in range(6):
        view_decay.render(
            grid,
            bass=0.9 if f == 0 else 0.0,
            beat_triggered=(f == 0),
            beat_intensity=0.9,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
    assert view_decay._push_activity > 0.5
    e_active_start = float(np.sum(view_decay._u_curr[1:18] ** 2))
    for _ in range(8):
        view_decay.render(
            grid, bass=0.0, beat_triggered=False, lut=lut, dt=1.0 / 60.0, row_offset=1
        )
    e_active_end = float(np.sum(view_decay._u_curr[1:18] ** 2))

    for _ in range(8):
        view_decay.render(
            grid, bass=0.0, beat_triggered=False, lut=lut, dt=1.0 / 60.0, row_offset=1
        )
    assert view_decay._push_activity < 0.05
    e_idle_start = float(np.sum(view_decay._u_curr[1:18] ** 2))
    for _ in range(8):
        view_decay.render(
            grid, bass=0.0, beat_triggered=False, lut=lut, dt=1.0 / 60.0, row_offset=1
        )
    e_idle_end = float(np.sum(view_decay._u_curr[1:18] ** 2))

    active_ratio = e_active_end / max(1e-6, e_active_start)
    idle_ratio = e_idle_end / max(1e-6, e_idle_start)
    assert idle_ratio > active_ratio
