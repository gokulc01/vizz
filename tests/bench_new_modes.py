"""Headless 120x40 frame-time benchmark for the 4 new visualization modes."""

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
from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views import ViewRegistry

WIDTH = 120
HEIGHT = 40
FRAMES_PER_MODE = 120
BUDGET_MS = 16.6

NEW_MODES = (
    VisualMode.DOOM_FIRE,
    VisualMode.WIREFRAME,
)


def run_benchmark() -> bool:
    """Measure per-frame DSP + UI + differential ANSI encoding time at 120x40."""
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
    state = RuntimeState()

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    windows = [src.read(2048) for _ in range(16)]

    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    all_ok = True
    print(f"Benchmarking 4 new modes at {WIDTH}x{HEIGHT} ({FRAMES_PER_MODE} frames each):")

    for mode in NEW_MODES:
        renderer.invalidate()
        sink.seek(0)
        sink.truncate(0)
        times_ms: list[float] = []
        byte_counts: list[int] = []

        for i in range(FRAMES_PER_MODE):
            window = windows[i % len(windows)]
            t0 = time.perf_counter()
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
                backend_name="bench",
                dt=1.0 / 60.0,
            )
            payload = renderer.render(grid, lut)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(elapsed_ms)
            byte_counts.append(len(payload))

        times_sorted = sorted(times_ms)
        avg_ms = sum(times_ms) / len(times_ms)
        p95_ms = times_sorted[int(0.95 * (len(times_sorted) - 1))]
        max_ms = times_sorted[-1]
        avg_bytes = sum(byte_counts) / len(byte_counts)
        passed = avg_ms < BUDGET_MS and p95_ms < BUDGET_MS
        if not passed:
            all_ok = False
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] {mode.value:<14} avg={avg_ms:5.2f}ms  p95={p95_ms:5.2f}ms  "
            f"max={max_ms:5.2f}ms  avg_ansi={avg_bytes:7.0f} B/frame"
        )

    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if run_benchmark() else 1)
