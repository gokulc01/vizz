"""All-modes 120x40 benchmark and profiler for CPU, allocations, and ANSI bandwidth."""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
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
WARMUP_FRAMES = 30
MEASURE_FRAMES = 300
ALLOC_FRAMES = 100


def _make_harness() -> tuple[
    ThemeLUT,
    CellGrid,
    ViewRegistry,
    FFTProcessor,
    AudioMetricsProcessor,
    SpectrumSmoother,
    SpectrumSmoother,
    WaveformProcessor,
    VectorscopeProcessor,
    list[np.ndarray],
    io.BytesIO,
    FrameRenderer,
]:
    _, theme = get_theme("cyberpunk")
    plot_h = HEIGHT - 1
    lut = ThemeLUT(theme, height=plot_h)
    grid = CellGrid(WIDTH, HEIGHT)
    views = ViewRegistry(width=WIDTH, height=plot_h)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=WIDTH)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono_smoother = SpectrumSmoother(num_bins=WIDTH, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=WIDTH, channels=2)
    wave_proc = WaveformProcessor(width=WIDTH * 2)
    vector_proc = VectorscopeProcessor(max_points=1024)

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    windows = [src.read(2048) for _ in range(16)]
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)
    return (
        lut,
        grid,
        views,
        fft_proc,
        metrics_proc,
        mono_smoother,
        stereo_smoother,
        wave_proc,
        vector_proc,
        windows,
        sink,
        renderer,
    )


def benchmark_mode(mode: VisualMode) -> dict[str, float | str | bool]:
    """Benchmark a single registered mode at 120x40."""
    (
        lut,
        grid,
        views,
        fft_proc,
        metrics_proc,
        mono_smoother,
        stereo_smoother,
        wave_proc,
        vector_proc,
        windows,
        sink,
        renderer,
    ) = _make_harness()
    state = RuntimeState(mode=mode)

    def step(idx: int) -> bytes:
        render_mode_frame(
            mode,
            grid=grid,
            sample_window=windows[idx % len(windows)],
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
        return renderer.render(grid, lut)

    for i in range(WARMUP_FRAMES):
        step(i)
        sink.seek(0)
        sink.truncate(0)

    view_ms: list[float] = []
    total_ms: list[float] = []
    ansi_bytes: list[int] = []

    for i in range(MEASURE_FRAMES):
        t0 = time.perf_counter()
        render_mode_frame(
            mode,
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
        t1 = time.perf_counter()
        payload = renderer.render(grid, lut)
        t2 = time.perf_counter()
        sink.seek(0)
        sink.truncate(0)
        view_ms.append((t1 - t0) * 1000.0)
        total_ms.append((t2 - t0) * 1000.0)
        ansi_bytes.append(len(payload))

    # Measure steady-state heap allocations in a separate pass.
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    for i in range(ALLOC_FRAMES):
        step(i)
        sink.seek(0)
        sink.truncate(0)
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    stats = snap_after.compare_to(snap_before, "lineno")
    alloc_count = sum(max(0, s.count_diff) for s in stats) / ALLOC_FRAMES
    alloc_kb = sum(max(0, s.size_diff) for s in stats) / ALLOC_FRAMES / 1024.0

    v_arr = np.asarray(view_ms, dtype=np.float64)
    t_arr = np.asarray(total_ms, dtype=np.float64)
    mean_bytes = float(np.mean(ansi_bytes))

    v_mean = float(np.mean(v_arr))
    v_p95 = float(np.percentile(v_arr, 95))
    t_mean = float(np.mean(t_arr))
    t_p95 = float(np.percentile(t_arr, 95))
    mb_s = (mean_bytes * 60.0) / (1024.0 * 1024.0)
    flagged = t_mean >= 4.0 or t_p95 >= 8.0

    return {
        "mode": mode.value,
        "view_mean_ms": v_mean,
        "view_p95_ms": v_p95,
        "total_mean_ms": t_mean,
        "total_p95_ms": t_p95,
        "ansi_b": mean_bytes,
        "mb_s": mb_s,
        "alloc_count": alloc_count,
        "alloc_kb": alloc_kb,
        "flagged": flagged,
    }


def profile_mode(mode: VisualMode, frames: int = 120) -> None:
    """Print cProfile top 10 tottime/cumtime and tracemalloc top lines for ``mode``."""
    (
        lut,
        grid,
        views,
        fft_proc,
        metrics_proc,
        mono_smoother,
        stereo_smoother,
        wave_proc,
        vector_proc,
        windows,
        sink,
        renderer,
    ) = _make_harness()
    state = RuntimeState(mode=mode)

    for i in range(WARMUP_FRAMES):
        render_mode_frame(
            mode,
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
        sink.seek(0)
        sink.truncate(0)

    pr = cProfile.Profile()
    pr.enable()
    for i in range(frames):
        render_mode_frame(
            mode,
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
        sink.seek(0)
        sink.truncate(0)
    pr.disable()

    print(f"\n=== cProfile ({mode.value}, {frames} frames) — top 10 tottime ===")
    pstats.Stats(pr).sort_stats("tottime").print_stats(10)
    print(f"=== cProfile ({mode.value}, {frames} frames) — top 10 cumtime ===")
    pstats.Stats(pr).sort_stats("cumtime").print_stats(10)

    tracemalloc.start()
    snap_a = tracemalloc.take_snapshot()
    for i in range(ALLOC_FRAMES):
        render_mode_frame(
            mode,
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
        sink.seek(0)
        sink.truncate(0)
    snap_b = tracemalloc.take_snapshot()
    tracemalloc.stop()
    print(f"=== tracemalloc ({mode.value}, {ALLOC_FRAMES} frames) — top 8 ===")
    for stat in snap_b.compare_to(snap_a, "lineno")[:8]:
        print(f"  {stat}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark all vizz modes at 120x40.")
    parser.add_argument(
        "--profile-flagged",
        action="store_true",
        help="Run cProfile + tracemalloc on all modes exceeding targets.",
    )
    parser.add_argument("--mode", type=str, default=None, help="Benchmark/profile single mode.")
    args = parser.parse_args()

    modes = [VisualMode(args.mode)] if args.mode else list(VisualMode)
    rows = [benchmark_mode(m) for m in modes]
    rows.sort(key=lambda r: float(r["total_p95_ms"]), reverse=True)

    print(
        "| Mode | View Mean | View P95 | Total Mean | Total P95 | ANSI B/f | MB/s @60 | "
        "Allocs/f | Alloc KB/f | Status |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    flagged_modes: list[VisualMode] = []
    for r in rows:
        status = "FLAG" if r["flagged"] else "OK"
        if r["flagged"]:
            flagged_modes.append(VisualMode(str(r["mode"])))
        print(
            f"| {r['mode']:<15} | {float(r['view_mean_ms']):6.3f} ms | "
            f"{float(r['view_p95_ms']):6.3f} ms | {float(r['total_mean_ms']):6.3f} ms | "
            f"{float(r['total_p95_ms']):6.3f} ms | {float(r['ansi_b']):8.0f} | "
            f"{float(r['mb_s']):5.2f} | {float(r['alloc_count']):6.2f} | "
            f"{float(r['alloc_kb']):6.2f} | {status} |"
        )

    if args.profile_flagged:
        for fm in flagged_modes:
            profile_mode(fm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
