"""End-to-end profiler for vizz at 120x40 (startup, per-stage, cProfile, tracemalloc, GC)."""

from __future__ import annotations

import cProfile
import gc
import io
import os
import pstats
import pty
import resource
import select
import statistics
import subprocess
import sys
import threading
import time
import tracemalloc
from collections import defaultdict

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
from vizz.ui.postprocess import FXMode, PostProcessor
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import ThemeLUT, get_theme
from vizz.ui.views import ViewRegistry

WIDTH = 120
HEIGHT = 40
WARMUP_FRAMES = 60
MEASURE_FRAMES = 300
ALLOC_FRAMES = 100
GC_FRAMES = 600


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def profile_cold_startup() -> None:
    """Measure python3 -X importtime for vizz.main and component initialization."""
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", "import vizz.main"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    cold_ms = (time.perf_counter_ns() - t0) / 1e6

    imports: list[tuple[float, float, str]] = []
    for line in proc.stderr.splitlines():
        if not line.startswith("import time:"):
            continue
        rest = line[len("import time:") :].strip()
        parts = [p.strip() for p in rest.split("|")]
        if len(parts) != 3 or parts[0] == "self [us]":
            continue
        self_us = int(parts[0])
        cum_us = int(parts[1])
        mod = parts[2].strip()
        imports.append((cum_us / 1000.0, self_us / 1000.0, mod))

    imports.sort(key=lambda x: x[0], reverse=True)
    print("\n## 1. Cold Startup & Import Profile")
    print(f"- Total `python3 -X importtime -c 'import vizz.main'` wall time: **{cold_ms:.1f} ms**")
    print("\n| Rank | Module | Cumulative (ms) | Self (ms) |")
    print("| ---: | :--- | ---: | ---: |")
    for idx, (cum_ms, self_ms, mod) in enumerate(imports[:10], 1):
        print(f"| {idx} | `{mod}` | {cum_ms:.2f} | {self_ms:.2f} |")

    # Component initialization timings
    t_cfg0 = time.perf_counter_ns()
    _ = RuntimeState()
    t_cfg = (time.perf_counter_ns() - t_cfg0) / 1e6

    t_dsp0 = time.perf_counter_ns()
    _ = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=WIDTH)
    _ = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    _ = SpectrumSmoother(num_bins=WIDTH, channels=1)
    _ = SpectrumSmoother(num_bins=WIDTH, channels=2)
    _ = WaveformProcessor(width=WIDTH * 2)
    _ = VectorscopeProcessor(max_points=1024)
    t_dsp = (time.perf_counter_ns() - t_dsp0) / 1e6

    t_ui0 = time.perf_counter_ns()
    _, theme = get_theme("cyberpunk")
    _ = ThemeLUT(theme, height=HEIGHT - 1)
    _ = CellGrid(WIDTH, HEIGHT)
    _ = FrameRenderer(stream=io.BytesIO())
    _ = PostProcessor(WIDTH, HEIGHT)
    t_ui = (time.perf_counter_ns() - t_ui0) / 1e6

    t_views0 = time.perf_counter_ns()
    _ = ViewRegistry(width=WIDTH, height=HEIGHT - 1)
    t_views = (time.perf_counter_ns() - t_views0) / 1e6

    print(
        f"\n- Component init: `config` **{t_cfg:.2f} ms**, `dsp` **{t_dsp:.2f} ms**, "
        f"`themes+grid+renderer+fx` **{t_ui:.2f} ms**, "
        f"`ViewRegistry (16 views)` **{t_views:.2f} ms**"
    )


def _make_audio_windows(count: int = 32) -> list[np.ndarray]:
    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    windows: list[np.ndarray] = []
    for i in range(count):
        w = src.read(2048).copy()
        # Inject periodic beat transients every 15 frames
        if i % 15 == 0:
            w *= 1.8
            np.clip(w, -1.0, 1.0, out=w)
        windows.append(w)
    return windows


def profile_stages_all_modes() -> None:
    """Measure per-stage timings across every registered mode at 120x40."""
    windows = _make_audio_windows(32)
    _, static_theme = get_theme("cyberpunk")
    _, rgb_theme = get_theme("rgb_loop")

    # Non-readable pipe for select.select input_poll timing
    r_fd, w_fd = os.pipe()
    os.set_blocking(r_fd, False)

    # Real PTY with draining reader thread to measure kernel PTY write overhead
    master_fd, slave_fd = pty.openpty()
    stop_drain = threading.Event()

    def _drain_pty() -> None:
        while not stop_drain.is_set():
            ready, _, _ = select.select([master_fd], [], [], 0.02)
            if ready:
                try:
                    os.read(master_fd, 65536)
                except OSError:
                    break

    drain_thread = threading.Thread(target=_drain_pty, daemon=True)
    drain_thread.start()
    pty_stream = os.fdopen(slave_fd, "wb", buffering=0)

    # Measure input_poll_ms and theme_ms independently
    poll_ms: list[float] = []
    for _ in range(MEASURE_FRAMES):
        t0 = time.perf_counter_ns()
        select.select([r_fd], [], [], 0.0)
        poll_ms.append((time.perf_counter_ns() - t0) / 1e6)

    static_lut = ThemeLUT(static_theme, height=HEIGHT - 1)
    rgb_lut = ThemeLUT(rgb_theme, height=HEIGHT - 1)
    static_theme_ms: list[float] = []
    rgb_theme_ms: list[float] = []
    for _ in range(MEASURE_FRAMES):
        t0 = time.perf_counter_ns()
        static_lut.update(1.0 / 60.0)
        static_theme_ms.append((time.perf_counter_ns() - t0) / 1e6)
        t0 = time.perf_counter_ns()
        rgb_lut.update(1.0 / 60.0)
        rgb_theme_ms.append((time.perf_counter_ns() - t0) / 1e6)

    # Measure PostProcessor OFF vs active SHAKE_CHROMA
    pp = PostProcessor(WIDTH, HEIGHT)
    pp_grid = CellGrid(WIDTH, HEIGHT)
    pp_off_ms: list[float] = []
    pp_on_ms: list[float] = []
    for f in range(MEASURE_FRAMES):
        pp_grid.chars[:, :] = "⣿"
        pp_grid.fg[:, :] = 32
        t0 = time.perf_counter_ns()
        pp.apply(pp_grid, static_lut, fx_mode=FXMode.OFF, bass=0.9, beat_triggered=True)
        pp_off_ms.append((time.perf_counter_ns() - t0) / 1e6)

        t0 = time.perf_counter_ns()
        pp.apply(
            pp_grid,
            static_lut,
            fx_mode=FXMode.SHAKE_CHROMA,
            bass=0.95,
            beat_triggered=(f % 4 == 0),
        )
        pp_on_ms.append((time.perf_counter_ns() - t0) / 1e6)

    print("\n## 2. Per-Stage End-to-End Breakdown (`120x40`, 60 warmup + 300 measured frames)")
    print(
        f"- `input_poll_ms`: mean **{statistics.mean(poll_ms):.4f} ms**, "
        f"p95 **{_pct(poll_ms, 0.95):.4f} ms**"
    )
    print(
        f"- `theme_ms`: static mean **{statistics.mean(static_theme_ms):.4f} ms** | "
        f"`rgb_loop` mean **{statistics.mean(rgb_theme_ms):.4f} ms** "
        f"(p95 **{_pct(rgb_theme_ms, 0.95):.4f} ms**)"
    )
    print(
        f"- `postprocess_ms`: OFF mean **{statistics.mean(pp_off_ms):.4f} ms** | "
        f"active `chroma` mean **{statistics.mean(pp_on_ms):.4f} ms** "
        f"(p95 **{_pct(pp_on_ms, 0.95):.4f} ms**)"
    )

    rows: list[dict[str, float | str]] = []
    for mode in VisualMode:
        lut = ThemeLUT(static_theme, height=HEIGHT - 1)
        grid = CellGrid(WIDTH, HEIGHT)
        views = ViewRegistry(width=WIDTH, height=HEIGHT - 1)
        fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=WIDTH)
        metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
        mono_smoother = SpectrumSmoother(num_bins=WIDTH, channels=1)
        stereo_smoother = SpectrumSmoother(num_bins=WIDTH, channels=2)
        wave_proc = WaveformProcessor(width=WIDTH * 2)
        vector_proc = VectorscopeProcessor(max_points=1024)
        fft_scaler = None
        wave_scaler = None
        sink = io.BytesIO()
        renderer = FrameRenderer(stream=sink)
        state = RuntimeState(mode=mode)

        # Wrap view.render locally to separate DSP+HUD from view_ms cleanly
        view_obj = views.get(mode)
        orig_render = view_obj.render  # type: ignore[attr-defined]
        last_view_ns = 0

        def _timed_view_render(
            *args: object,
            _orig: object = orig_render,
            **kwargs: object,
        ) -> object:
            nonlocal last_view_ns
            vt0 = time.perf_counter_ns()
            res = _orig(*args, **kwargs)  # type: ignore[operator]
            last_view_ns = time.perf_counter_ns() - vt0
            return res

        view_obj.render = _timed_view_render  # type: ignore[attr-defined]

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
                fft_scaler=fft_scaler,
                wave_scaler=wave_scaler,
            )
            renderer.render(grid, lut)
            sink.seek(0)
            sink.truncate(0)

        dsp_hud_ms: list[float] = []
        view_ms: list[float] = []
        ansi_ms: list[float] = []
        pty_ms: list[float] = []
        total_ms: list[float] = []
        ansi_bytes: list[int] = []
        dirty_pcts: list[float] = []

        prev_chars = grid.chars.copy()
        prev_fg = grid.fg.copy()
        prev_bg = grid.bg.copy()
        total_cells = WIDTH * HEIGHT

        for i in range(MEASURE_FRAMES):
            last_view_ns = 0
            t0 = time.perf_counter_ns()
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
                fft_scaler=fft_scaler,
                wave_scaler=wave_scaler,
            )
            t_frame_end = time.perf_counter_ns()

            dirty = int(
                np.count_nonzero(
                    (grid.chars != prev_chars) | (grid.fg != prev_fg) | (grid.bg != prev_bg)
                )
            )
            np.copyto(prev_chars, grid.chars)
            np.copyto(prev_fg, grid.fg)
            np.copyto(prev_bg, grid.bg)
            dirty_pcts.append(100.0 * dirty / total_cells)

            t_a0 = time.perf_counter_ns()
            payload = renderer.render(grid, lut)
            t_a1 = time.perf_counter_ns()

            t_p0 = time.perf_counter_ns()
            if payload:
                pty_stream.write(payload)
            t_p1 = time.perf_counter_ns()

            sink.seek(0)
            sink.truncate(0)

            v_ms = last_view_ns / 1e6
            dh_ms = max(0.0, (t_frame_end - t0 - last_view_ns) / 1e6)
            a_ms = (t_a1 - t_a0) / 1e6
            p_ms = (t_p1 - t_p0) / 1e6

            dsp_hud_ms.append(dh_ms)
            view_ms.append(v_ms)
            ansi_ms.append(a_ms)
            pty_ms.append(p_ms)
            total_ms.append(dh_ms + v_ms + a_ms)
            ansi_bytes.append(len(payload))

        mean_b = statistics.mean(ansi_bytes)
        rows.append(
            {
                "mode": mode.value,
                "dsp_hud_ms": statistics.mean(dsp_hud_ms),
                "view_ms": statistics.mean(view_ms),
                "ansi_ms": statistics.mean(ansi_ms),
                "pty_ms": statistics.mean(pty_ms),
                "total_mean": statistics.mean(total_ms),
                "total_p95": _pct(total_ms, 0.95),
                "total_p99": _pct(total_ms, 0.99),
                "ansi_b": mean_b,
                "dirty_pct": statistics.mean(dirty_pcts),
                "mb_s": (mean_b * 60.0) / (1024.0 * 1024.0),
            }
        )

    stop_drain.set()
    pty_stream.close()
    os.close(master_fd)
    drain_thread.join(timeout=1.0)
    os.close(r_fd)
    os.close(w_fd)

    rows.sort(key=lambda r: float(r["total_p95"]), reverse=True)
    print(
        "\n| Mode | DSP+HUD | View | ANSI Enc | PTY Wr | Total Mean | Total P95 | Total P99 | "
        "ANSI B/f | Dirty % | MB/s @60 |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['mode']:15s} | {r['dsp_hud_ms']:6.3f} | {r['view_ms']:6.3f} | "
            f"{r['ansi_ms']:6.3f} | {r['pty_ms']:6.3f} | {r['total_mean']:7.3f} ms | "
            f"{r['total_p95']:7.3f} ms | {r['total_p99']:7.3f} ms | {r['ansi_b']:8.0f} | "
            f"{r['dirty_pct']:6.1f}% | {r['mb_s']:6.2f} |"
        )


def _classify_subsystem(filename: str) -> str:
    norm = filename.replace("\\", "/")
    if "/vizz/dsp/" in norm:
        return "dsp"
    if "/vizz/ui/views/" in norm:
        return "views"
    if "/vizz/ui/canvas.py" in norm:
        return "canvas"
    if "/vizz/ui/renderer.py" in norm:
        return "ansi_renderer"
    if "/vizz/ui/postprocess.py" in norm:
        return "postprocess"
    if "/vizz/main.py" in norm or "/vizz/ui/themes.py" in norm:
        return "main_loop"
    return "other/numpy/stdlib"


def profile_cprofile_and_memory_gc() -> None:
    """Run cProfile, tracemalloc, and GC callback profiling across representative modes."""
    windows = _make_audio_windows(32)
    _, theme = get_theme("rgb_loop")
    lut = ThemeLUT(theme, height=HEIGHT - 1)
    grid = CellGrid(WIDTH, HEIGHT)
    views = ViewRegistry(width=WIDTH, height=HEIGHT - 1)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=WIDTH)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono_smoother = SpectrumSmoother(num_bins=WIDTH, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=WIDTH, channels=2)
    wave_proc = WaveformProcessor(width=WIDTH * 2)
    vector_proc = VectorscopeProcessor(max_points=1024)
    post_proc = PostProcessor(WIDTH, HEIGHT)
    sink = io.BytesIO()
    renderer = FrameRenderer(stream=sink)

    rep_modes = [VisualMode.MESH_GRID, VisualMode.KALEIDOSCOPE, VisualMode.SPECTRUM]

    def run_rep_step(idx: int) -> None:
        m = rep_modes[(idx // 50) % len(rep_modes)]
        state = RuntimeState(mode=m)
        lut.update((1.0 / 60.0) * 1.0)
        render_mode_frame(
            m,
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
        post_proc.apply(
            grid,
            lut,
            fx_mode=FXMode.SHAKE_CHROMA,
            bass=0.85,
            beat_triggered=(idx % 15 == 0),
            row_offset=1,
        )
        renderer.render(grid, lut)
        sink.seek(0)
        sink.truncate(0)

    for i in range(WARMUP_FRAMES):
        run_rep_step(i)

    # 3. Whole-program cProfile
    pr = cProfile.Profile()
    pr.enable()
    for i in range(MEASURE_FRAMES):
        run_rep_step(i)
    pr.disable()

    ps = pstats.Stats(pr)
    stats_dict = ps.stats  # type: ignore[attr-defined]
    by_sub: dict[str, float] = defaultdict(float)
    entries: list[tuple[float, float, int, str]] = []
    for (fn, line, func), (_cc, nc, tt, ct, _callers) in stats_dict.items():
        by_sub[_classify_subsystem(fn)] += tt
        entries.append((tt, ct, nc, f"{os.path.basename(fn)}:{line}({func})"))

    total_tt = sum(by_sub.values()) or 1.0
    print(
        "\n## 3. Whole-Program CPU Hotspots "
        "(`cProfile`, 300 frames: mesh_grid + kaleidoscope + spectrum + rgb_loop + chroma)"
    )
    print("\n| Subsystem | Self Time (ms) | Share |")
    print("| :--- | ---: | ---: |")
    for sub, tt in sorted(by_sub.items(), key=lambda x: x[1], reverse=True):
        print(f"| `{sub}` | {tt * 1000.0:.1f} | {100.0 * tt / total_tt:.1f}% |")

    entries.sort(key=lambda x: x[0], reverse=True)
    print("\n### Top 20 by `tottime`")
    print("| Rank | Function | Calls | Tottime (ms) | Cumtime (ms) |")
    print("| ---: | :--- | ---: | ---: | ---: |")
    for idx, (tt, ct, nc, label) in enumerate(entries[:20], 1):
        print(f"| {idx} | `{label}` | {nc} | {tt * 1000.0:.2f} | {ct * 1000.0:.2f} |")

    entries.sort(key=lambda x: x[1], reverse=True)
    print("\n### Top 20 by `cumtime`")
    print("| Rank | Function | Calls | Cumtime (ms) | Tottime (ms) |")
    print("| ---: | :--- | ---: | ---: | ---: |")
    for idx, (tt, ct, nc, label) in enumerate(entries[:20], 1):
        print(f"| {idx} | `{label}` | {nc} | {ct * 1000.0:.2f} | {tt * 1000.0:.2f} |")

    # 4. Memory, Steady-State Allocations & GC Pauses
    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    for i in range(ALLOC_FRAMES):
        run_rep_step(i)
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()

    diffs = snap2.compare_to(snap1, "lineno")
    tot_allocs = sum(max(0, d.count_diff) for d in diffs) / ALLOC_FRAMES
    tot_kb = sum(max(0, d.size_diff) for d in diffs) / 1024.0 / ALLOC_FRAMES
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print("\n## 4. Memory, Steady-State Allocations & GC Pauses")
    print(f"- Peak RSS: **{rss_mb:.1f} MB**")
    print(
        f"- Steady-state post-warmup net delta ({ALLOC_FRAMES} frames): "
        f"**{tot_allocs:.2f} allocs/frame**, **{tot_kb:.3f} KB/frame**"
    )
    print("\n| Rank | Allocation Site | Allocs/f | KB/f |")
    print("| ---: | :--- | ---: | ---: |")
    for idx, d in enumerate(diffs[:15], 1):
        loc = d.traceback.format()[0].strip()
        print(
            f"| {idx} | `{loc}` | {d.count_diff / ALLOC_FRAMES:+.2f} | "
            f"{d.size_diff / 1024.0 / ALLOC_FRAMES:+.3f} |"
        )

    gc_counts = {0: 0, 1: 0, 2: 0}
    gc_times: dict[int, list[float]] = {0: [], 1: [], 2: []}
    gc_start_ns: dict[int, int] = {}

    def _gc_cb(phase: str, info: dict[str, int]) -> None:
        gen = info["generation"]
        if phase == "start":
            gc_start_ns[gen] = time.perf_counter_ns()
        elif phase == "stop" and gen in gc_start_ns:
            dt_ms = (time.perf_counter_ns() - gc_start_ns[gen]) / 1e6
            gc_counts[gen] += 1
            gc_times[gen].append(dt_ms)

    gc.collect()
    gc.callbacks.append(_gc_cb)
    try:
        for i in range(GC_FRAMES):
            run_rep_step(i)
    finally:
        gc.callbacks.remove(_gc_cb)

    print(f"\n### GC Pauses Over {GC_FRAMES} Steady-State Frames")
    for gen in (0, 1, 2):
        times = gc_times[gen]
        max_ms = max(times) if times else 0.0
        tot_ms = sum(times)
        print(
            f"- Gen {gen}: **{gc_counts[gen]}** collections, "
            f"total **{tot_ms:.3f} ms**, max pause **{max_ms:.3f} ms**"
        )


def main() -> None:
    """Run full end-to-end profiling suite."""
    profile_cold_startup()
    profile_stages_all_modes()
    profile_cprofile_and_memory_gc()


if __name__ == "__main__":
    main()
