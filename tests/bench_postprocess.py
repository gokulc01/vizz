"""Headless 120x40 benchmark comparing OFF vs ON (idle) vs ON (active bass drop)."""

from __future__ import annotations

import io
import time

from visualizer.audio.mock import MockAudioSource
from visualizer.config import RuntimeState, VisualMode
from visualizer.dsp import (
    AudioMetricsProcessor,
    FFTProcessor,
    SpectrumSmoother,
    VectorscopeProcessor,
    WaveformProcessor,
)
from visualizer.main import render_mode_frame
from visualizer.ui.postprocess import FXMode, PostProcessor
from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views import ViewRegistry

WIDTH = 120
HEIGHT = 40
FRAMES = 120
MODES = (
    VisualMode.SPECTRUM,
    VisualMode.TERRAIN,
    VisualMode.DOOM_FIRE,
    VisualMode.LORENZ,
)


def _bench_case(
    mode: VisualMode,
    *,
    fx_mode: FXMode,
    bass: float,
    beat_triggered: bool,
) -> tuple[float, float, float]:
    _, theme = get_theme("cyberpunk")
    plot_height = HEIGHT - 1
    lut = ThemeLUT(theme, height=plot_height)
    grid = CellGrid(WIDTH, HEIGHT)
    views = ViewRegistry(width=WIDTH, height=plot_height)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=WIDTH)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono_smoother = SpectrumSmoother(num_bins=WIDTH, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=WIDTH, channels=2)
    wave_proc = WaveformProcessor(width=WIDTH * 2)
    vector_proc = VectorscopeProcessor(max_points=1024)
    state = RuntimeState(mode=mode, fx_mode=fx_mode.value)
    post_proc = PostProcessor(WIDTH, plot_height)

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    windows = [src.read(2048) for _ in range(16)]
    renderer = FrameRenderer(stream=io.BytesIO())
    renderer.invalidate()

    times_ms: list[float] = []
    byte_counts: list[int] = []

    for i in range(FRAMES):
        t0 = time.perf_counter()
        render_mode_frame(
            mode,
            grid=grid,
            sample_window=windows[i % 16],
            fft_proc=fft_proc,
            metrics_proc=metrics_proc,
            mono_smoother=mono_smoother,
            stereo_smoother=stereo_smoother,
            wave_proc=wave_proc,
            vector_proc=vector_proc,
            views=views,
            lut=lut,
            state=state,
            backend_name="bench",
            dt=1.0 / 60.0,
        )
        if fx_mode is not FXMode.OFF:
            post_proc.apply(
                grid,
                lut,
                fx_mode=fx_mode,
                bass=bass,
                beat_triggered=beat_triggered and (i % 8 == 0),
                dt=1.0 / 60.0,
                row_offset=1,
            )
        p = renderer.render(grid, lut)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        byte_counts.append(len(p))

    times_ms.sort()
    mean_ms = sum(times_ms) / FRAMES
    p95_ms = times_ms[int(0.95 * (FRAMES - 1))]
    mean_b = sum(byte_counts) / FRAMES
    return mean_ms, p95_ms, mean_b


def main() -> None:
    print(f"Post-Processing Benchmark @ {WIDTH}x{HEIGHT} ({FRAMES} frames/case):")
    for mode in MODES:
        off_m, off_p95, off_b = _bench_case(mode, fx_mode=FXMode.OFF, bass=0.0, beat_triggered=False)
        idl_m, idl_p95, idl_b = _bench_case(
            mode, fx_mode=FXMode.SHAKE_CHROMA, bass=0.2, beat_triggered=False
        )
        act_m, act_p95, act_b = _bench_case(
            mode, fx_mode=FXMode.SHAKE_CHROMA, bass=1.0, beat_triggered=True
        )
        print(
            f"  {mode.value:<12} | "
            f"OFF: {off_m:5.2f}/{off_p95:5.2f}ms ({off_b:6.0f} B) | "
            f"IDLE: {idl_m:5.2f}/{idl_p95:5.2f}ms ({idl_b:6.0f} B) | "
            f"DROP: {act_m:5.2f}/{act_p95:5.2f}ms ({act_b:6.0f} B)"
        )


if __name__ == "__main__":
    main()
