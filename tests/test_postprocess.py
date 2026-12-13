"""Deterministic unit tests for Bass-Shake + Chromatic Aberration post-processing."""

from __future__ import annotations

import io

import numpy as np

from visualizer.ui.postprocess import FXMode, PostProcessor
from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import FG_DEFAULT, FG_PEAK, RGB_INDEX_BASE, ThemeLUT, get_theme


def test_postprocess_zero_overhead_when_off_or_idle() -> None:
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    grid.set_text(3, 5, "████", fg_idx=30)

    orig_chars = grid.chars.copy()
    orig_fg = grid.fg.copy()
    orig_bg = grid.bg.copy()

    pp = PostProcessor(40, 12)
    # 1. FXMode.OFF -> untouched
    dx, dy = pp.apply(grid, lut, fx_mode=FXMode.OFF, bass=1.0, beat_triggered=True, dt=1 / 60)
    assert (dx, dy) == (0, 0)
    np.testing.assert_array_equal(grid.chars, orig_chars)
    np.testing.assert_array_equal(grid.fg, orig_fg)
    np.testing.assert_array_equal(grid.bg, orig_bg)

    # 2. FXMode.SHAKE_CHROMA below threshold -> untouched, zero extra ANSI bytes
    buf_a = io.BytesIO()
    ren_a = FrameRenderer(stream=buf_a)
    buf_b = io.BytesIO()
    ren_b = FrameRenderer(stream=buf_b)
    p_before = ren_a.render(grid, lut)
    dx, dy = pp.apply(grid, lut, fx_mode=FXMode.SHAKE_CHROMA, bass=0.2, beat_triggered=False, dt=1 / 60)
    assert (dx, dy) == (0, 0)
    assert pp.trauma == 0.0
    p_after = ren_b.render(grid, lut)
    assert p_before == p_after


def test_postprocess_trauma_clamp_and_bounds_safety() -> None:
    sizes = [(40, 12), (120, 40), (200, 50)]
    _, theme = get_theme("ember")
    pp = PostProcessor(40, 12)

    for w, h in sizes:
        lut = ThemeLUT(theme, height=h - 1)
        grid = CellGrid(w, h)
        grid.set_text(0, 0, "STATUS", fg_idx=10)
        grid.chars[1:, :] = "█"
        grid.fg[1:, :] = 40

        for fx_mode in (FXMode.SHAKE, FXMode.SHAKE_CHROMA):
            pp.reset()
            for _ in range(15):
                grid.chars[1:, :] = "█"
                grid.fg[1:, :] = 40
                dx, dy = pp.apply(
                    grid,
                    lut,
                    fx_mode=fx_mode,
                    bass=1.0,
                    beat_triggered=True,
                    dt=1 / 60,
                    row_offset=1,
                )
                assert -2 <= dx <= 2
                assert -1 <= dy <= 1
                assert 0.0 <= pp.trauma <= 1.0
                # Status row 0 must remain untouched
                assert "".join(grid.chars[0, :6]) == "STATUS"

                if fx_mode is FXMode.SHAKE:
                    if dx > 0:
                        assert np.all(grid.chars[1:, :dx] == " ")
                        assert np.all(grid.fg[1:, :dx] == FG_DEFAULT)
                    elif dx < 0:
                        assert np.all(grid.chars[1:, dx:] == " ")
                        assert np.all(grid.fg[1:, dx:] == FG_DEFAULT)


def test_postprocess_chromatic_split_shifts_r_plus1_b_minus1_g_center() -> None:
    _, mono = get_theme("monochrome")  # peak_rgb = (255, 255, 255)
    lut = ThemeLUT(mono, height=10)
    grid = CellGrid(30, 10)
    grid.chars[5, 15] = "█"
    grid.fg[5, 15] = FG_PEAK

    pp = PostProcessor(30, 10)
    # Trigger peak trauma > 0.55
    dx, dy = pp.apply(
        grid,
        lut,
        fx_mode=FXMode.SHAKE_CHROMA,
        bass=1.0,
        beat_triggered=True,
        dt=1 / 60,
        row_offset=1,
    )
    assert pp.trauma > 0.55

    cy = 5 + dy
    cx = 15 + dx

    def decode_rgb(fg_idx: int) -> tuple[int, int, int]:
        assert fg_idx >= RGB_INDEX_BASE
        q = fg_idx - RGB_INDEX_BASE
        return (q >> 6) & 7, (q >> 3) & 7, q & 7

    r_l, g_l, b_l = decode_rgb(int(grid.fg[cy, cx - 1]))
    r_c, g_c, b_c = decode_rgb(int(grid.fg[cy, cx]))
    r_r, g_r, b_r = decode_rgb(int(grid.fg[cy, cx + 1]))

    assert (r_l, g_l, b_l) == (0, 0, 7)  # Blue shifted -1 col
    assert (r_c, g_c, b_c) == (0, 7, 0)  # Green anchored
    assert (r_r, g_r, b_r) == (7, 0, 0)  # Red shifted +1 col


def test_postprocess_toggle_reset_and_resize() -> None:
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    pp = PostProcessor(40, 12)

    pp.apply(grid, lut, fx_mode=FXMode.SHAKE, bass=1.0, beat_triggered=True, dt=1 / 60)
    assert pp.trauma > 0.0

    # Toggling OFF resets trauma cleanly
    pp.apply(grid, lut, fx_mode=FXMode.OFF, bass=1.0, beat_triggered=True, dt=1 / 60)
    assert pp.trauma == 0.0
    assert pp.last_offset == (0, 0)

    # Cycling FXMode
    m = FXMode.OFF.next()
    assert m is FXMode.SHAKE
    assert m.next() is FXMode.SHAKE_CHROMA
    assert m.next().next() is FXMode.OFF

    # Resize scratch buffers cleanly
    grid.resize(120, 40)
    lut.rebuild(theme, 39)
    pp.apply(grid, lut, fx_mode=FXMode.SHAKE_CHROMA, bass=1.0, beat_triggered=True, dt=1 / 60)
    assert pp.trauma > 0.5
