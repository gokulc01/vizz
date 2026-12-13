"""Headless 120x40 frame-time and allocation benchmark for Polar Kaleidoscope."""

from __future__ import annotations

import io
import time
import tracemalloc

import numpy as np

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
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import ThemeLUT, get_theme
from vizz.ui.views import ViewRegistry

WIDTH = 120
HEIGHT = 40
FRAMES = 300


def run_benchmark() -> bool:
    """Run 300 frames of Polar Kaleidoscope at 120x40 and report timings & allocations."""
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
    state = RuntimeState(mode=VisualMode.KALEIDOSCOPE)

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    windows = [src.read(2048) for _ in range(16)]

    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    # Warm up once before timing/tracing.
    render_mode_frame(
        mode=VisualMode.KALEIDOSCOPE,
        grid=grid,
        sample_window=windows[0],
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
    renderer.render(grid, lut)

    times_ms: list[float] = []
    byte_counts: list[int] = []

    for i in range(FRAMES):
        t0 = time.perf_counter()
        render_mode_frame(
            mode=VisualMode.KALEIDOSCOPE,
            grid=grid,
            sample_window=windows[i % len(windows)],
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
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        byte_counts.append(len(payload))

    # Measure per-frame heap allocation delta in a separate pass without distorting timings.
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    for i in range(FRAMES):
        render_mode_frame(
            mode=VisualMode.KALEIDOSCOPE,
            grid=grid,
            sample_window=windows[i % len(windows)],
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
        renderer.render(grid, lut)
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    stats = snap_after.compare_to(snap_before, "lineno")
    total_alloc_bytes = sum(max(0, s.size_diff) for s in stats)
    total_alloc_count = sum(max(0, s.count_diff) for s in stats)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    mean_bytes = float(np.mean(byte_counts))
    mb_per_sec = (mean_bytes * 60.0) / (1024.0 * 1024.0)

    print(
        f"kaleidoscope @ {WIDTH}x{HEIGHT} ({FRAMES} frames): "
        f"mean={mean_ms:.3f} ms, p95={p95_ms:.3f} ms, "
        f"ANSI={mean_bytes:.0f} B/f ({mb_per_sec:.2f} MB/s @ 60 FPS), "
        f"alloc_delta={total_alloc_count / FRAMES:.2f} allocs/f "
        f"({total_alloc_bytes / FRAMES:.1f} B/f)"
    )
    return mean_ms < 10.0 and p95_ms < 10.0


if __name__ == "__main__":
    raise SystemExit(0 if run_benchmark() else 1)
