"""Deterministic unit tests for the 3D Circular Ripple-Physics Mesh Grid mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT, PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.mesh_grid import MeshGridView


def test_mesh_grid_circular_geometry() -> None:
    """Verify all base mesh vertices lie within the circular disc (no square corners)."""
    view = MeshGridView(width=120, height=39, n_rings=20, n_spokes=36, radius=3.5)
    x = view._verts_3d[:, 0]
    z = view._verts_3d[:, 2]
    r_sq = x * x + z * z
    assert np.all(r_sq <= (3.5 * 3.5) + 1e-4)
    assert float(x[0]) == 0.0 and float(z[0]) == 0.0


def test_mesh_grid_center_to_edge_outward_flow_and_fast_settling() -> None:
    """Single center beat flows radially outward and settles < 2% within 3 seconds."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = MeshGridView(width=120, height=39, n_rings=20, n_spokes=36)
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
    outer_start = float(np.max(np.abs(view._u_curr[8:16])))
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

    # Step silently for 30 frames: wave crest moves outward to outer rings (~0.9-1.0s travel).
    for _ in range(30):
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
    outer_after = float(np.max(np.abs(view._u_curr[8:16])))
    assert outer_after > outer_start + 0.3

    # Step silently up to frame 180 (3.0 s @ 60 FPS): membrane settles < 2% of peak.
    for _ in range(145):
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
    assert peak_settled < peak_initial * 0.02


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
