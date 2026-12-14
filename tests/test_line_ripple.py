"""Deterministic unit tests for the 3D Line Ripple mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT, get_theme
from vizz.ui.views.line_ripple import LineRippleView


def test_line_ripple_frequency_localization_left_vs_right() -> None:
    """Low FFT bins excite the left side; high FFT bins excite the right side."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)

    v_left = LineRippleView(width=120, height=39)
    v_right = LineRippleView(width=120, height=39)

    bins_low = np.zeros(64, dtype=np.float32)
    bins_low[:16] = 1.0
    bins_high = np.zeros(64, dtype=np.float32)
    bins_high[-16:] = 1.0

    for _ in range(10):
        v_left.render(grid, bins_low, lut=lut, dt=1.0 / 60.0, row_offset=1)
        v_right.render(grid, bins_high, lut=lut, dt=1.0 / 60.0, row_offset=1)

    third = v_left._n_cols // 3
    left_energy_on_low = float(np.max(np.abs(v_left._u_curr[:, :third])))
    right_energy_on_low = float(np.max(np.abs(v_left._u_curr[:, -third:])))
    assert left_energy_on_low > right_energy_on_low + 0.30

    left_energy_on_high = float(np.max(np.abs(v_right._u_curr[:, :third])))
    right_energy_on_high = float(np.max(np.abs(v_right._u_curr[:, -third:])))
    assert right_energy_on_high > left_energy_on_high + 0.30


def test_line_ripple_traveling_wave_timing_and_settling() -> None:
    """Single FFT pulse travels >= 500 ms to far edges and settles cleanly in silence."""
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    view = LineRippleView(width=120, height=39)

    pulse = np.full(64, 1.0, dtype=np.float32)
    silent = np.zeros(64, dtype=np.float32)
    mid_col = view._n_cols // 2

    hist: list[np.ndarray] = []
    for f in range(180):
        view.render(
            grid,
            pulse if f == 0 else silent,
            beat_triggered=(f == 0),
            beat_intensity=1.0 if f == 0 else 0.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        hist.append(view._u_curr[:, mid_col].copy())

    arr = np.array(hist)
    src_peak = int(np.argmax(arr[:, view._src_row]))
    far_top_peak = int(np.argmax(arr[:, 6]))
    far_bot_peak = int(np.argmax(arr[:, 36]))

    assert src_peak <= 2
    assert far_top_peak >= 30  # >= 500 ms at 60 FPS
    assert far_bot_peak >= 30  # >= 500 ms at 60 FPS
    assert float(arr[far_top_peak, 6]) > 0.10
    assert float(np.max(np.abs(view._u_curr))) < 0.15


def test_line_ripple_extreme_speed_02x_3x_stress() -> None:
    """Run 320 frames under extreme sustained audio at 0.2x and 3.0x speed."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    bins = np.ones(64, dtype=np.float32)

    for speed in (0.2, 3.0):
        view = LineRippleView(width=120, height=39)
        dt = speed / 60.0
        for _ in range(320):
            grid.clear()
            view.render(
                grid,
                bins,
                bass=1.0,
                treble=1.0,
                beat_triggered=True,
                beat_intensity=1.0,
                lut=lut,
                dt=dt,
                row_offset=1,
                animate=True,
            )
            assert np.all(np.isfinite(view._u_curr))
            assert np.all(np.isfinite(view._verts_3d))

    assert np.all((lut.lut_256 >= 0) & (lut.lut_256 <= 255))
    assert np.all((lut.palette_rgb_vals >= 0) & (lut.palette_rgb_vals <= 255))
    assert float(np.max(view._fg_all)) < PALETTE_SIZE


def test_line_ripple_resize_and_themes_including_rgb_loop() -> None:
    """Render across 40x12, 120x40, 200x50 and static + rgb_loop themes."""
    view = LineRippleView(width=40, height=11)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)
    bins = np.linspace(0.2, 1.0, 64, dtype=np.float32)

    for theme_name in ("cyberpunk", "synthwave", "magma", "rgb_loop"):
        _, theme = get_theme(theme_name)
        for w, h in ((40, 12), (120, 40), (200, 50)):
            plot_h = h - 1
            lut = ThemeLUT(theme, height=plot_h)
            lut.update(1.0 / 60.0)
            grid = CellGrid(w, h)
            renderer.invalidate()
            view.render(
                grid,
                bins,
                bass=0.7,
                treble=0.6,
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
