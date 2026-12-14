"""Headless tests for quantized themes, canvases, diff renderer, and all 5 modes."""

from __future__ import annotations

import io

from vizz.audio.mock import MockAudioSource
from vizz.config import RuntimeState, VisualMode
from vizz.dsp import (
    AudioMetricsProcessor,
    FFTProcessor,
    SpectrumSmoother,
    VectorscopeProcessor,
    WaveformProcessor,
)
from vizz.main import render_mode_frame
from vizz.ui.canvas import BrailleCanvas, HalfBlockCanvas
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import THEMES, ThemeLUT, get_theme
from vizz.ui.views import ViewRegistry


def test_theme_lut_quantized_truecolor_and_resize() -> None:
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=12)
    assert len(lut.row_ansi) == 12
    assert len(lut.palette_fg) == 66  # 64 quantized + peak + header
    assert len(lut.palette_bg) == 64
    assert all(seq.startswith("\x1b[38;2;") and seq.endswith("m") for seq in lut.palette_fg)
    assert all(seq.startswith("\x1b[48;2;") and seq.endswith("m") for seq in lut.palette_bg)

    _, nord = get_theme("nord")
    lut.rebuild(nord, height=5)
    assert len(lut.row_ansi) == 5
    assert lut.theme == nord
    assert len(THEMES) >= 3


def test_braille_and_halfblock_canvas_bounds_safety() -> None:
    braille = BrailleCanvas(width=10, height=5)
    # Out-of-bounds pixels and lines must not raise
    braille.set_pixel(-5, -5, 10)
    braille.set_pixel(100, 100, 10)
    braille.draw_line(-2, 0, 25, 25, 12)
    grid = CellGrid(10, 5)
    braille.blit_to(grid, row_offset=0)

    half = HalfBlockCanvas(width=10, height=5)
    half.set_pixel(-1, 0, 5)
    half.set_pixel(10, 10, 5)
    half.set_pixel(2, 0, 10)
    half.set_pixel(2, 1, 20)
    half.scroll_left(1)
    half.blit_to(grid, row_offset=0)
    assert grid.chars[0][1] == "▀"


def test_differential_renderer_emits_only_changes() -> None:
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=10)
    grid = CellGrid(20, 6)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    grid.set_text(0, 0, "hello", fg_idx=10)
    first = renderer.render(grid, lut)
    assert b"hello" in first
    assert b"\x1b[2J" not in first

    # Identical second frame emits zero bytes
    second = renderer.render(grid, lut)
    assert second == b""

    # Small change emits only the delta
    grid.set_text(0, 4, "!", fg_idx=10)
    third = renderer.render(grid, lut)
    assert len(third) < len(first)
    assert b"!" in third


def test_all_modes_render_and_cycle_cleanly() -> None:
    width, height = 40, 12
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=height - 1)
    grid = CellGrid(width, height)
    views = ViewRegistry(width=width, height=height - 1)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=1024, num_bins=width)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=1024)
    mono_smoother = SpectrumSmoother(num_bins=width, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=width, channels=2)
    wave_proc = WaveformProcessor(width=width * 2)
    vector_proc = VectorscopeProcessor(max_points=512)
    state = RuntimeState()

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    window = src.read(1024)

    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    mode = VisualMode.SPECTRUM
    seen: list[VisualMode] = []
    for _ in range(len(VisualMode)):
        seen.append(mode)
        renderer.invalidate()
        render_mode_frame(
            mode,
            grid=grid,
            sample_window=window,
            fft_proc=fft_proc,
            metrics_proc=metrics_proc,
            mono_smoother=mono_smoother,
            stereo_smoother=stereo_smoother,
            wave_proc=wave_proc,
            vector_proc=vector_proc,
            views=views,
            lut=lut,
            state=state,
            backend_name="mock",
            dt=1.0 / 60.0,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        mode = mode.next()

    assert len(set(seen)) == len(VisualMode)
    assert mode == VisualMode.SPECTRUM
    assert mode.prev() == VisualMode.LINE_RIPPLE


def _apply_ansi_to_screen(
    screen: list[list[tuple[str, str, str]]],
    payload: bytes,
) -> None:
    """Minimal ANSI interpreter for testing differential vs full-frame equivalence."""
    import re

    text = payload.decode("utf-8")
    r, c = 0, 0
    fg, bg = "\x1b[39m", "\x1b[49m"
    token_re = re.compile(r"\x1b\[\??[0-9;]*[A-Za-z]|.")
    for tok in token_re.findall(text):
        if tok.startswith("\x1b["):
            if tok.startswith("\x1b[?"):
                continue
            if tok.endswith("H"):
                body = tok[2:-1]
                parts = body.split(";") if body else ["1", "1"]
                r = int(parts[0]) - 1
                c = int(parts[1]) - 1
            elif tok == "\x1b[K":
                if 0 <= r < len(screen):
                    for k in range(max(0, c), len(screen[0])):
                        screen[r][k] = (" ", "\x1b[39m", bg)
            elif tok.endswith("m"):
                params = tok[2:-1].split(";")
                i = 0
                while i < len(params):
                    p = params[i]
                    if p == "0" or p == "":
                        fg, bg = "\x1b[39m", "\x1b[49m"
                        i += 1
                    elif p == "39":
                        fg = "\x1b[39m"
                        i += 1
                    elif p == "49":
                        bg = "\x1b[49m"
                        i += 1
                    elif p == "38" and i + 4 < len(params) and params[i + 1] == "2":
                        fg = f"\x1b[38;2;{params[i + 2]};{params[i + 3]};{params[i + 4]}m"
                        i += 5
                    elif p == "48" and i + 4 < len(params) and params[i + 1] == "2":
                        bg = f"\x1b[48;2;{params[i + 2]};{params[i + 3]};{params[i + 4]}m"
                        i += 5
                    else:
                        i += 1
        else:
            if 0 <= r < len(screen) and 0 <= c < len(screen[0]):
                eff_fg = "\x1b[39m" if tok in (" ", "\u2800") else fg
                screen[r][c] = (tok, eff_fg, bg)
            c += 1


def test_differential_rendering_matches_full_redraw_screen_state() -> None:
    w, h = 24, 8
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=h)
    grid = CellGrid(w, h)

    diff_buf = io.BytesIO()
    diff_renderer = FrameRenderer(stream=diff_buf)
    full_buf = io.BytesIO()
    full_renderer = FrameRenderer(stream=full_buf)

    screen_diff = [[(" ", "\x1b[39m", "\x1b[49m") for _ in range(w)] for _ in range(h)]
    screen_full = [[(" ", "\x1b[39m", "\x1b[49m") for _ in range(w)] for _ in range(h)]

    for frame_idx in range(4):
        grid.clear()
        grid.set_text(0, 0, f"frame-{frame_idx}", fg_idx=10 + frame_idx * 8)
        grid.chars[2 + frame_idx][3] = "▀"
        grid.fg[2 + frame_idx][3] = 20
        grid.bg[2 + frame_idx][3] = 40

        p_diff = diff_renderer.render(grid, lut)
        full_renderer.invalidate()
        p_full = full_renderer.render(grid, lut)

        _apply_ansi_to_screen(screen_diff, p_diff)
        _apply_ansi_to_screen(screen_full, p_full)
        assert screen_diff == screen_full


def test_dec2026_framing_and_cursor_gap_threshold() -> None:
    w, h = 24, 4
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=h)
    grid = CellGrid(w, h)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    # First frame: full redraw wrapped in DEC 2026
    grid.set_text(1, 2, "A", fg_idx=10)
    grid.set_text(1, 5, "B", fg_idx=10)  # gap of 2 cells (<= 4)
    p1 = renderer.render(grid, lut)
    assert p1.startswith(b"\x1b[?2026h")
    assert p1.endswith(b"\x1b[?2026l")

    # Second frame: modify col 2 and col 5 (gap of 2 <= 4 -> no second \x1b[2;6H)
    grid.set_text(1, 2, "C", fg_idx=10)
    grid.set_text(1, 5, "D", fg_idx=10)
    p2 = renderer.render(grid, lut)
    assert p2.startswith(b"\x1b[?2026h")
    assert p2.endswith(b"\x1b[?2026l")
    assert b"\x1b[2;6H" not in p2


def test_zero_unbounded_growth_across_mode_switches_and_resizes() -> None:
    import gc
    import tracemalloc

    from vizz.audio.mock import MockAudioSource
    from vizz.config import RuntimeState
    from vizz.dsp import (
        AudioMetricsProcessor,
        FFTProcessor,
        SpectrumSmoother,
        VectorscopeProcessor,
        WaveformProcessor,
    )
    from vizz.main import render_mode_frame

    sizes = [(40, 12), (120, 40), (200, 50)]
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    views = ViewRegistry(width=40, height=11)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=1024, num_bins=40)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=1024)
    mono_smoother = SpectrumSmoother(num_bins=40, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=40, channels=2)
    wave_proc = WaveformProcessor(width=80)
    vector_proc = VectorscopeProcessor(max_points=512)
    state = RuntimeState()
    window = MockAudioSource(sample_rate=48_000, channels=2).read(1024)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    # Warm up once
    for w, h in sizes:
        grid.resize(w, h)
        lut.rebuild(theme, h - 1)
        fft_proc.resize(w)
        for m in VisualMode:
            renderer.invalidate()
            render_mode_frame(
                m,
                grid=grid,
                sample_window=window,
                fft_proc=fft_proc,
                metrics_proc=metrics_proc,
                mono_smoother=mono_smoother,
                stereo_smoother=stereo_smoother,
                wave_proc=wave_proc,
                vector_proc=vector_proc,
                views=views,
                lut=lut,
                state=state,
                backend_name="test",
                dt=1 / 60,
            )
            renderer.render(grid, lut)
            sink.seek(0)
            sink.truncate(0)

    gc.collect()
    tracemalloc.start()
    mem_c1 = 0
    for cycle in range(4):
        for w, h in sizes:
            grid.resize(w, h)
            lut.rebuild(theme, h - 1)
            fft_proc.resize(w)
            for m in VisualMode:
                renderer.invalidate()
                render_mode_frame(
                    m,
                    grid=grid,
                    sample_window=window,
                    fft_proc=fft_proc,
                    metrics_proc=metrics_proc,
                    mono_smoother=mono_smoother,
                    stereo_smoother=stereo_smoother,
                    wave_proc=wave_proc,
                    vector_proc=vector_proc,
                    views=views,
                    lut=lut,
                    state=state,
                    backend_name="test",
                    dt=1 / 60,
                )
                renderer.render(grid, lut)
                sink.seek(0)
                sink.truncate(0)
        if cycle == 0:
            gc.collect()
            mem_c1, _ = tracemalloc.get_traced_memory()
    gc.collect()
    mem_c4, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Net retained heap growth between cycle 1 and cycle 4 must be near zero (< 64 KB)
    assert (mem_c4 - mem_c1) < 64 * 1024


def test_frame_renderer_zero_loss_ansi_and_deadband() -> None:
    from vizz.ui.themes import RGB_INDEX_BASE

    w, h = 24, 4
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=h)
    grid = CellGrid(w, h)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf, rgb_deadband=16)

    # Near-black background palette 0 emits \x1b[49m, while black FG emits explicit 38;2;0;0;0
    grid.chars[0, 0] = "A"
    grid.fg[0, 0] = RGB_INDEX_BASE  # (0, 0, 0)
    grid.bg[0, 0] = 0
    grid.set_text(1, 0, "HELLO", fg_idx=20)
    p1 = renderer.render(grid, lut)
    assert b"38;2;0;0;0" in p1
    assert b"48;2;0;0;0" not in p1
    assert b"\x1b[K" in p1

    # Clearing trailing characters emits \x1b[K instead of spaces
    grid.set_text(1, 0, "     ", fg_idx=-1)
    p2 = renderer.render(grid, lut)
    assert b"\x1b[K" in p2

    # Tiny RGB delta (< 16 L1) is suppressed by perceptual deadband
    renderer2 = FrameRenderer(stream=io.BytesIO(), rgb_deadband=16)
    g2 = CellGrid(8, 2)
    g2.chars[0, 0] = "X"
    # q_idx = 0b111_000_000 (red=255, green=0, blue=0) vs 0b111_000_001 (blue=36 -> d=36)
    # Use palette index 30 vs 31 or quantized RGB indices with small step
    g2.fg[0, 0] = 30
    renderer2.render(g2, lut)
    # Same char, tiny delta (or identical): if L1 < 16, suppressed; if L1 >= 16, emitted
    r0, g0, b0 = (int(x) for x in lut.palette_rgb_vals[30])
    small_idx = None
    for cand in range(64):
        rc, gc, bc = (int(x) for x in lut.palette_rgb_vals[cand])
        l1 = abs(rc - r0) + abs(gc - g0) + abs(bc - b0)
        if 0 < l1 < 16 and (rc >= 12 or gc >= 12 or bc >= 12):
            small_idx = cand
            break
    if small_idx is not None:
        g2.fg[0, 0] = small_idx
        p_suppressed = renderer2.render(g2, lut)
        assert p_suppressed == b""

    # Forced redraw always emits even with unchanged cells
    renderer2.invalidate()
    p_forced = renderer2.render(g2, lut)
    assert len(p_forced) > 0


def test_braille_canvas_draw_lines_sizes_and_clipping() -> None:
    import numpy as np

    for w, h in ((40, 12), (120, 40), (192, 48)):
        canvas = BrailleCanvas(w, h)
        x0 = np.array([-10, 0, canvas.sub_width - 1, -5], dtype=np.int32)
        y0 = np.array([-5, 0, 0, canvas.sub_height + 5], dtype=np.int32)
        x1 = np.array(
            [canvas.sub_width + 10, canvas.sub_width - 1, 0, w],
            dtype=np.int32,
        )
        y1 = np.array([canvas.sub_height + 5, canvas.sub_height - 1, 10, -3], dtype=np.int32)
        canvas.draw_lines(x0, y0, x1, y1, fg_idx=32)
        assert int(np.count_nonzero(canvas._masks)) > 0


def test_black_fg_glyph_and_dim_ember_never_reset_to_default_white() -> None:
    from vizz.ui.themes import RGB_INDEX_BASE, Theme

    w, h = 16, 4
    dim_theme = Theme(
        name="dim_ember_test",
        stops=((0, 0, 0), (8, 2, 0), (255, 100, 0)),
        peak_rgb=(255, 255, 255),
        header_rgb=(200, 200, 200),
    )
    lut = ThemeLUT(dim_theme, height=h)
    grid = CellGrid(w, h)
    renderer = FrameRenderer(stream=io.BytesIO(), rgb_deadband=16)

    # 1. Non-space glyphs with (0, 0, 0) FG (mirror_spectrum center line case)
    grid.chars[0, 2] = "─"
    grid.fg[0, 2] = RGB_INDEX_BASE  # (0, 0, 0)
    grid.chars[1, 2] = "▄"
    grid.fg[1, 2] = 0  # palette 0 (0, 0, 0)

    # 2. Dim Braille dot with RGB < 12 (doom_fire cooling ember case)
    dim_idx = next(k for k in range(64) if 0 < max(int(x) for x in lut.palette_rgb_vals[k]) < 12)
    grid.chars[2, 4] = "\u2801"
    grid.fg[2, 4] = dim_idx

    payload = renderer.render(grid, lut)
    screen = [[(" ", "\x1b[39m", "\x1b[49m") for _ in range(w)] for _ in range(h)]
    _apply_ansi_to_screen(screen, payload)

    assert screen[0][2][0] == "─"
    assert screen[0][2][1] == "\x1b[38;2;0;0;0m"
    assert screen[1][2][0] == "▄"
    assert screen[1][2][1] == "\x1b[38;2;0;0;0m"
    assert screen[2][4][0] == "\u2801"
    assert screen[2][4][1] != "\x1b[39m"
    assert screen[2][4][1] == lut.palette_fg[dim_idx]


def test_mirror_spectrum_and_doom_fire_no_default_fg_on_nonspace_glyphs() -> None:
    from vizz.audio.mock import MockAudioSource
    from vizz.config import RuntimeState
    from vizz.dsp import (
        AudioMetricsProcessor,
        FFTProcessor,
        SpectrumSmoother,
        VectorscopeProcessor,
        WaveformProcessor,
    )
    from vizz.main import render_mode_frame

    w, h = 80, 24
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=h - 1)
    grid = CellGrid(w, h)
    views = ViewRegistry(width=w, height=h - 1)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=1024, num_bins=w)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=1024)
    mono_smoother = SpectrumSmoother(num_bins=w, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=w, channels=2)
    wave_proc = WaveformProcessor(width=w * 2)
    vector_proc = VectorscopeProcessor(max_points=512)
    state = RuntimeState()
    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")

    for mode in (VisualMode.MIRROR_SPECTRUM, VisualMode.DOOM_FIRE):
        renderer = FrameRenderer(stream=io.BytesIO(), rgb_deadband=16)
        screen = [[(" ", "\x1b[39m", "\x1b[49m") for _ in range(w)] for _ in range(h)]
        for _ in range(30):
            window = src.read(1024)
            render_mode_frame(
                mode,
                grid=grid,
                sample_window=window,
                fft_proc=fft_proc,
                metrics_proc=metrics_proc,
                mono_smoother=mono_smoother,
                stereo_smoother=stereo_smoother,
                wave_proc=wave_proc,
                vector_proc=vector_proc,
                views=views,
                lut=lut,
                state=state,
                backend_name="mock",
                dt=1.0 / 60.0,
            )
            payload = renderer.render(grid, lut)
            _apply_ansi_to_screen(screen, payload)
            for row in screen:
                for ch, fg, _bg in row:
                    if ch not in (" ", "\u2800"):
                        assert fg != "\x1b[39m"
