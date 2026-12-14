"""Entry point, CLI argument parsing, thread orchestration, and fixed 60 FPS loop."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from vizz import __version__
from vizz.audio import AudioBackendError, AudioSource, MockAudioSource, detect_audio_backend
from vizz.buffer import SPSCRingBuffer
from vizz.config import FPS_PRESETS, AudioConfig, RuntimeState, VisualizerConfig, VisualMode
from vizz.dsp import (
    AudioMetrics,
    AudioMetricsProcessor,
    AutoScaler,
    FFTProcessor,
    SpectrumSmoother,
    VectorscopeProcessor,
    WaveformProcessor,
)
from vizz.ui import (
    THEMES,
    Action,
    CellGrid,
    FrameRenderer,
    FXMode,
    InputHandler,
    PostProcessor,
    TerminalManager,
    ThemeLUT,
    get_theme,
)
from vizz.ui.views import ViewRegistry
from vizz.ui.views.spectrum import MODE_LABELS, write_status_bar

_HELP_EPILOG = """\
live keybindings:
  Tab / m        Cycle visualization mode forward
  Shift+Tab      Cycle visualization mode backward
  t / T          Cycle color theme forward / backward
  x              Cycle post-processing FX (off -> shake -> chroma)
  g              Toggle Auto-Gain Control (AGC) on / off
  f              Cycle target FPS (15 -> 30 -> 60 -> 90)
  + / -          Increase / decrease input gain
  ] / [          Increase / decrease smoothing
  . / ,          Increase / decrease animation speed (0.2x - 3.0x)
  v              Toggle top status bar (HUD) on / off
  Space          Pause / freeze current frame
  q / Ctrl+C     Quit and restore terminal
"""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="vizz",
        description="Lightweight 60+ FPS 24-bit Truecolor terminal music visualizer for Linux",
        epilog=_HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    vis_group = parser.add_argument_group("Visualization")
    vis_group.add_argument(
        "--mode",
        type=str.lower,
        choices=[m.value for m in VisualMode],
        default=VisualMode.SPECTRUM.value,
        help="Initial visualization mode (default: spectrum)",
    )
    vis_group.add_argument(
        "--theme",
        type=str.lower,
        choices=[t.name for t in THEMES],
        default="cyberpunk",
        help="Initial color theme (default: cyberpunk; see --list-themes)",
    )
    vis_group.add_argument(
        "--fx",
        type=str.lower,
        choices=[m.value for m in FXMode],
        default=FXMode.OFF.value,
        help="Initial post-processing effect (default: off)",
    )

    perf_group = parser.add_argument_group("Performance & Terminal")
    perf_group.add_argument(
        "--fps",
        type=int,
        choices=FPS_PRESETS,
        default=60,
        help="Target frame rate preset (default: 60)",
    )
    perf_group.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Animation/simulation speed multiplier in [0.2, 3.0] (default: 1.0)",
    )

    audio_group = parser.add_argument_group("Audio")
    audio_group.add_argument(
        "--backend",
        type=str.lower,
        choices=["auto", "pipewire", "pulseaudio", "mock"],
        default="auto",
        help="Audio capture backend (default: auto)",
    )
    audio_group.add_argument(
        "--device",
        default=None,
        help="Optional sink/monitor device override (default: follow active output)",
    )
    audio_group.add_argument(
        "--sample-rate",
        type=int,
        default=48_000,
        help="Audio sample rate in Hz (default: 48000)",
    )
    audio_group.add_argument(
        "--demo",
        action="store_true",
        help="Run with built-in synthetic audio generator (no audio hardware needed)",
    )

    info_group = parser.add_argument_group("Information")
    info_group.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    info_group.add_argument(
        "--list-modes",
        action="store_true",
        help="List all available visualization modes and exit",
    )
    info_group.add_argument(
        "--list-themes",
        action="store_true",
        help="List all available Truecolor themes and exit",
    )
    args = parser.parse_args(argv)
    if not (RuntimeState.MIN_SPEED <= args.speed <= RuntimeState.MAX_SPEED):
        parser.error(
            f"--speed must be between {RuntimeState.MIN_SPEED} and {RuntimeState.MAX_SPEED}, "
            f"got {args.speed}"
        )
    return args


def _audio_producer_loop(
    source: AudioSource,
    ring: SPSCRingBuffer,
    block_size: int,
    stop_event: threading.Event,
    error_holder: list[Exception],
) -> None:
    """Continuously read stereo PCM blocks from ``source`` into ``ring``."""
    try:
        source.start()
        while not stop_event.is_set():
            samples = source.read(block_size)
            if samples.size > 0:
                ring.write(samples)
    except Exception as exc:  # noqa: BLE001 - surface cleanly to main thread
        if not stop_event.is_set():
            error_holder.append(exc)
    finally:
        source.stop()


def _apply_actions(
    actions: list[Action],
    state: RuntimeState,
    lut: ThemeLUT,
    plot_h: int,
    renderer: FrameRenderer,
    post_proc: PostProcessor | None = None,
    fft_scaler: AutoScaler | None = None,
    wave_scaler: AutoScaler | None = None,
) -> None:
    """Apply user keybinding actions to runtime state."""
    for action in actions:
        if action is Action.QUIT:
            state.running = False
        elif action is Action.CYCLE_MODE_NEXT:
            state.mode = state.mode.next()
            if fft_scaler is not None:
                fft_scaler.reset()
            if wave_scaler is not None:
                wave_scaler.reset()
            renderer.invalidate()
        elif action is Action.CYCLE_MODE_PREV:
            state.mode = state.mode.prev()
            if fft_scaler is not None:
                fft_scaler.reset()
            if wave_scaler is not None:
                wave_scaler.reset()
            renderer.invalidate()
        elif action is Action.CYCLE_THEME:
            idx, theme = get_theme(state.theme_index + 1)
            state.theme_index = idx
            lut.rebuild(theme, plot_h)
            renderer.invalidate()
        elif action is Action.CYCLE_THEME_PREV:
            idx, theme = get_theme(state.theme_index - 1)
            state.theme_index = idx
            lut.rebuild(theme, plot_h)
            renderer.invalidate()
        elif action is Action.GAIN_UP:
            state.adjust_gain(0.2)
        elif action is Action.GAIN_DOWN:
            state.adjust_gain(-0.2)
        elif action is Action.SMOOTH_UP:
            state.adjust_smoothing(0.05)
        elif action is Action.SMOOTH_DOWN:
            state.adjust_smoothing(-0.05)
        elif action is Action.SPEED_UP:
            state.adjust_speed(0.1)
        elif action is Action.SPEED_DOWN:
            state.adjust_speed(-0.1)
        elif action is Action.CYCLE_FPS:
            state.cycle_fps()
        elif action is Action.CYCLE_FX:
            state.fx_mode = FXMode(state.fx_mode).next().value
            if post_proc is not None:
                post_proc.reset()
            renderer.invalidate()
        elif action is Action.TOGGLE_AGC:
            state.auto_scale = not state.auto_scale
            if fft_scaler is not None:
                fft_scaler.reset()
            if wave_scaler is not None:
                wave_scaler.reset()
        elif action is Action.TOGGLE_HUD:
            state.show_hud = not state.show_hud
            renderer.invalidate()
        elif action is Action.TOGGLE_PAUSE:
            state.paused = not state.paused


def render_mode_frame(
    mode: VisualMode,
    *,
    grid: CellGrid,
    sample_window: NDArray[np.float32],
    fft_proc: FFTProcessor,
    metrics_proc: AudioMetricsProcessor | None = None,
    mono_smoother: SpectrumSmoother,
    stereo_smoother: SpectrumSmoother,
    wave_proc: WaveformProcessor,
    vector_proc: VectorscopeProcessor,
    views: ViewRegistry,
    lut: ThemeLUT,
    state: RuntimeState,
    backend_name: str,
    dt: float,
    fft_scaler: AutoScaler | None = None,
    wave_scaler: AutoScaler | None = None,
) -> None:
    """Run the active DSP pipeline and populate ``grid`` for ``mode``."""
    grid.clear()
    _, active_theme = get_theme(state.theme_index)
    if state.show_hud:
        row_offset = write_status_bar(
            grid,
            mode=mode.value,
            theme=active_theme.name,
            backend=backend_name,
            gain=state.gain,
            smoothing=state.smoothing,
            fps=state.fps_actual,
            paused=state.paused,
            fx=state.fx_mode,
            speed=state.speed,
            auto_scale=state.auto_scale,
        )
    else:
        row_offset = 1 if grid.height >= 3 else 0
    sim_dt = dt * state.speed

    if mode is VisualMode.SPECTRUM:
        use_agc = state.auto_scale and fft_scaler is not None
        raw_bins = fft_proc.process(sample_window, gain=1.0 if use_agc else state.gain)
        if use_agc:
            assert fft_scaler is not None
            fft_scaler.scale_into(raw_bins, raw_bins, dt=dt, gain=state.gain)
        smooth_bins, peaks = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        views.spectrum.render(grid, smooth_bins, peaks, lut=lut, row_offset=row_offset)
    elif mode is VisualMode.VECTORSCOPE:
        use_agc = state.auto_scale and wave_scaler is not None
        points = vector_proc.process(sample_window, gain=1.0 if use_agc else state.gain)
        if use_agc:
            assert wave_scaler is not None
            wave_scaler.scale_into(points, points, dt=dt, gain=state.gain)
        views.vectorscope.render(grid, points, lut=lut, row_offset=row_offset)
    elif mode is VisualMode.WAVEFORM:
        use_agc = state.auto_scale and wave_scaler is not None
        wave_samples = wave_proc.process(sample_window, gain=1.0 if use_agc else state.gain)
        if use_agc:
            assert wave_scaler is not None
            wave_scaler.scale_into(wave_samples, wave_samples, dt=dt, gain=state.gain)
        views.waveform.render(grid, wave_samples, lut=lut, row_offset=row_offset)
    elif mode is VisualMode.MIRROR_SPECTRUM:
        use_agc = state.auto_scale and fft_scaler is not None
        stereo_bins = fft_proc.process_stereo(sample_window, gain=1.0 if use_agc else state.gain)
        if use_agc:
            assert fft_scaler is not None
            fft_scaler.scale_into(stereo_bins, stereo_bins, dt=dt, gain=state.gain)
        smooth_stereo, stereo_peaks = stereo_smoother.update(
            stereo_bins,
            dt=dt,
            smoothing=state.smoothing,
        )
        views.mirror_spectrum.render(
            grid,
            smooth_stereo,
            stereo_peaks,
            lut=lut,
            row_offset=row_offset,
        )
    elif mode is VisualMode.DOOM_FIRE:
        raw_bins = fft_proc.process(sample_window, gain=state.gain)
        smooth_bins, _ = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
                mags=fft_proc.last_mags,
            )
            if metrics_proc is not None
            else None
        )
        views.doom_fire.render(
            grid,
            smooth_bins,
            lut=lut,
            bass=metrics.bass if metrics is not None else None,
            mid=metrics.mid if metrics is not None else None,
            treble=metrics.treble if metrics is not None else None,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            dt=sim_dt,
            row_offset=row_offset,
            step=not state.paused,
        )
    elif mode is VisualMode.WIREFRAME:
        assert metrics_proc is not None
        metrics = metrics_proc.process(
            sample_window,
            gain=state.gain,
            smoothing=state.smoothing,
            dt=dt,
        )
        views.wireframe.render(
            grid,
            bass=metrics.bass,
            mid=metrics.mid,
            treble=metrics.treble,
            beat_intensity=metrics.beat_intensity,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.TERRAIN:
        raw_bins = fft_proc.process(sample_window, gain=state.gain)
        smooth_bins, _ = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
                mags=fft_proc.last_mags,
            )
            if metrics_proc is not None
            else None
        )
        views.terrain.render(
            grid,
            smooth_bins,
            bass=metrics.bass if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.LORENZ:
        assert metrics_proc is not None
        metrics = metrics_proc.process(
            sample_window,
            gain=state.gain,
            smoothing=state.smoothing,
            dt=dt,
        )
        views.lorenz.render(
            grid,
            bass=metrics.bass,
            mid=metrics.mid,
            treble=metrics.treble,
            beat_intensity=metrics.beat_intensity,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.HELIX:
        stereo_bins = fft_proc.process_stereo(sample_window, gain=state.gain)
        smooth_stereo, _ = stereo_smoother.update(
            stereo_bins,
            dt=dt,
            smoothing=state.smoothing,
        )
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
            )
            if metrics_proc is not None
            else None
        )
        views.helix.render(
            grid,
            smooth_stereo,
            bass=metrics.bass if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            chroma=metrics.chroma if metrics is not None else None,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.TUNNEL:
        raw_bins = fft_proc.process(sample_window, gain=state.gain)
        smooth_bins, _ = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
                mags=fft_proc.last_mags,
            )
            if metrics_proc is not None
            else None
        )
        views.tunnel.render(
            grid,
            smooth_bins,
            bass=metrics.bass if metrics is not None else 0.0,
            mid=metrics.mid if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.ORBITAL:
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
            )
            if metrics_proc is not None
            else None
        )
        views.orbital.render(
            grid,
            chroma=metrics.chroma if metrics is not None else None,
            bass=metrics.bass if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.RADIAL:
        use_agc = state.auto_scale and fft_scaler is not None
        raw_bins = fft_proc.process(sample_window, gain=1.0 if use_agc else state.gain)
        if use_agc:
            assert fft_scaler is not None
            fft_scaler.scale_into(raw_bins, raw_bins, dt=dt, gain=state.gain)
        smooth_bins, _ = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
                mags=fft_proc.last_mags,
            )
            if metrics_proc is not None
            else None
        )
        views.radial.render(
            grid,
            smooth_bins,
            bass=metrics.bass if metrics is not None else 0.0,
            mid=metrics.mid if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.KALEIDOSCOPE:
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
            )
            if metrics_proc is not None
            else None
        )
        views.kaleidoscope.render(
            grid,
            bass=metrics.bass if metrics is not None else 0.0,
            mid=metrics.mid if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.MOIRE:
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
            )
            if metrics_proc is not None
            else None
        )
        views.moire.render(
            grid,
            bass=metrics.bass if metrics is not None else 0.0,
            mid=metrics.mid if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.MESH_GRID:
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
            )
            if metrics_proc is not None
            else None
        )
        views.mesh_grid.render(
            grid,
            bass=metrics.bass if metrics is not None else 0.0,
            mid=metrics.mid if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.GRAVITY_SWARM:
        raw_bins = fft_proc.process(sample_window, gain=state.gain)
        smooth_bins, _ = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
                mags=fft_proc.last_mags,
            )
            if metrics_proc is not None
            else None
        )
        views.gravity_swarm.render(
            grid,
            smooth_bins,
            bass=metrics.bass if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )
    elif mode is VisualMode.LINE_RIPPLE:
        raw_bins = fft_proc.process(sample_window, gain=state.gain)
        smooth_bins, _ = mono_smoother.update(raw_bins, dt=dt, smoothing=state.smoothing)
        metrics = (
            metrics_proc.process(
                sample_window,
                gain=state.gain,
                smoothing=state.smoothing,
                dt=dt,
                mags=fft_proc.last_mags,
            )
            if metrics_proc is not None
            else None
        )
        views.line_ripple.render(
            grid,
            smooth_bins,
            bass=metrics.bass if metrics is not None else 0.0,
            treble=metrics.treble if metrics is not None else 0.0,
            beat_triggered=metrics.beat_triggered if metrics is not None else False,
            beat_intensity=metrics.beat_intensity if metrics is not None else 0.0,
            lut=lut,
            dt=sim_dt,
            row_offset=row_offset,
            animate=not state.paused,
        )


def run(config: VisualizerConfig, source: AudioSource, *, initial_fx: str = "off") -> int:
    """Run the audio producer thread and fixed-pacing terminal render loop."""
    ring = SPSCRingBuffer(capacity=config.ring_capacity, channels=config.audio.channels)
    stop_event = threading.Event()
    producer_errors: list[Exception] = []

    theme_idx, theme = get_theme(config.initial_theme)
    state = RuntimeState(
        mode=config.initial_mode,
        theme_index=theme_idx,
        gain=config.initial_gain,
        smoothing=config.initial_smoothing,
        speed=config.initial_speed,
        target_fps=config.target_fps,
        fx_mode=initial_fx,
    )

    fft_proc = FFTProcessor(
        sample_rate=config.audio.sample_rate,
        fft_size=config.dsp.fft_size,
        num_bins=80,
        min_freq_hz=config.dsp.min_freq_hz,
        max_freq_hz=config.dsp.max_freq_hz,
        min_db=config.dsp.min_db,
        max_db=config.dsp.max_db,
    )
    metrics_proc = AudioMetricsProcessor(
        sample_rate=config.audio.sample_rate,
        fft_size=config.dsp.fft_size,
    )
    mono_smoother = SpectrumSmoother(num_bins=80, channels=1, peak_decay=config.dsp.peak_decay)
    stereo_smoother = SpectrumSmoother(num_bins=80, channels=2, peak_decay=config.dsp.peak_decay)
    wave_proc = WaveformProcessor(width=160)
    vector_proc = VectorscopeProcessor(max_points=1024)
    fft_scaler = AutoScaler(min_floor=0.10, percentile=95.0, bipolar=False)
    wave_scaler = AutoScaler(min_floor=0.10, percentile=100.0, bipolar=True)

    renderer = FrameRenderer()
    input_handler = InputHandler()
    post_proc = PostProcessor()
    sample_window: NDArray[np.float32] = np.zeros(
        (config.dsp.fft_size, config.audio.channels),
        dtype=np.float32,
    )

    producer = threading.Thread(
        target=_audio_producer_loop,
        args=(source, ring, config.audio.block_size, stop_event, producer_errors),
        name="audio-producer",
        daemon=True,
    )
    producer.start()

    target_dt = 1.0 / max(1, state.target_fps)
    last_frame = time.perf_counter()
    next_frame = last_frame + target_dt

    def _on_interrupt() -> None:
        state.running = False

    try:
        with TerminalManager(on_interrupt=_on_interrupt) as term:
            width, height = term.get_size()
            plot_height = max(1, height - 1 if height >= 3 else height)
            lut = ThemeLUT(theme, plot_height)
            grid = CellGrid(width, height)
            views = ViewRegistry(width=width, height=plot_height)
            fft_proc.resize(width)
            mono_smoother.resize(width, channels=1)
            stereo_smoother.resize(width, channels=2)
            wave_proc.resize(width * 2)

            has_drawn = False
            last_written = -1
            silent_frames = 0
            last_fx_metrics: AudioMetrics | None = None

            while state.running:
                now = time.perf_counter()
                dt = max(1e-4, now - last_frame)
                last_frame = now
                state.fps_actual = 1.0 / dt

                if producer_errors:
                    raise producer_errors[0]

                if term.consume_resize():
                    width, height = term.get_size()
                    plot_height = max(1, height - 1 if height >= 3 else height)
                    _, active_theme = get_theme(state.theme_index)
                    lut.rebuild(active_theme, plot_height)
                    grid.resize(width, height)
                    fft_proc.resize(width)
                    mono_smoother.resize(width, channels=1)
                    stereo_smoother.resize(width, channels=2)
                    wave_proc.resize(width * 2)
                    renderer.invalidate()

                actions = input_handler.poll()
                if actions:
                    _apply_actions(
                        actions,
                        state,
                        lut,
                        plot_height,
                        renderer,
                        post_proc,
                        fft_scaler=fft_scaler,
                        wave_scaler=wave_scaler,
                    )
                    if Action.TOGGLE_HUD in actions:
                        has_drawn = False
                    target_dt = 1.0 / state.target_fps
                    if not state.running:
                        break

                if not state.paused or not has_drawn:
                    cur_written = ring.total_written
                    has_new_audio = cur_written != last_written
                    if has_new_audio:
                        ring.read_latest(config.dsp.fft_size, out=sample_window)
                        last_written = cur_written
                        if float(np.max(np.abs(sample_window))) < 1e-4:
                            silent_frames += 1
                        else:
                            silent_frames = 0

                    if not state.paused:
                        lut.update(dt * state.speed)

                    render_mode_frame(
                        state.mode,
                        grid=grid,
                        sample_window=sample_window,
                        fft_proc=fft_proc,
                        metrics_proc=metrics_proc,
                        mono_smoother=mono_smoother,
                        stereo_smoother=stereo_smoother,
                        wave_proc=wave_proc,
                        vector_proc=vector_proc,
                        views=views,
                        lut=lut,
                        state=state,
                        backend_name=source.name,
                        dt=dt,
                        fft_scaler=fft_scaler,
                        wave_scaler=wave_scaler,
                    )
                    fx = FXMode(state.fx_mode)
                    if fx is not FXMode.OFF and not state.paused:
                        if has_new_audio or last_fx_metrics is None:
                            last_fx_metrics = metrics_proc.process(
                                sample_window,
                                gain=state.gain,
                                smoothing=state.smoothing,
                                dt=dt,
                            )
                        post_proc.apply(
                            grid,
                            lut,
                            fx_mode=fx,
                            bass=last_fx_metrics.bass,
                            beat_triggered=last_fx_metrics.beat_triggered
                            if has_new_audio
                            else False,
                            dt=dt,
                            row_offset=1 if height >= 3 else 0,
                        )
                    has_drawn = True
                elif state.show_hud:
                    _, active_theme = get_theme(state.theme_index)
                    write_status_bar(
                        grid,
                        mode=state.mode.value,
                        theme=active_theme.name,
                        backend=source.name,
                        gain=state.gain,
                        smoothing=state.smoothing,
                        fps=state.fps_actual,
                        paused=state.paused,
                        fx=state.fx_mode,
                        speed=state.speed,
                        auto_scale=state.auto_scale,
                    )

                renderer.render(grid, lut)

                # Gracefully lower refresh rate during extended silence on static modes
                effective_dt = (
                    max(target_dt, 1.0 / 15.0)
                    if (
                        silent_frames > state.target_fps
                        and state.mode
                        in (
                            VisualMode.SPECTRUM,
                            VisualMode.VECTORSCOPE,
                            VisualMode.WAVEFORM,
                            VisualMode.MIRROR_SPECTRUM,
                        )
                    )
                    else target_dt
                )
                remaining = next_frame - time.perf_counter()
                if remaining > 0.0005:
                    time.sleep(remaining)
                next_frame += effective_dt
                if next_frame < time.perf_counter() - effective_dt:
                    next_frame = time.perf_counter() + effective_dt
    except AudioBackendError as exc:
        print(f"Audio error: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_event.set()
        source.stop()
        producer.join(timeout=1.5)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)

    if args.list_modes:
        print("Available visualization modes:")
        for m in VisualMode:
            label = MODE_LABELS.get(m.value, m.value)
            print(f"  {m.value:<16} {label}")
        return 0

    if args.list_themes:
        print("Available Truecolor themes:")
        for t in THEMES:
            print(f"  {t.name}")
        return 0

    audio_cfg = AudioConfig(
        sample_rate=args.sample_rate,
        channels=2,
        backend="mock" if args.demo else args.backend,
        device=args.device,
    )
    cfg = VisualizerConfig(
        audio=audio_cfg,
        target_fps=args.fps,
        initial_mode=VisualMode(args.mode),
        initial_theme=args.theme,
        initial_speed=args.speed,
    )

    try:
        if args.demo:
            source: AudioSource = MockAudioSource(
                sample_rate=cfg.audio.sample_rate,
                channels=cfg.audio.channels,
                signal="multi",
                realtime=True,
            )
        else:
            source = detect_audio_backend(
                cfg.audio.backend,
                sample_rate=cfg.audio.sample_rate,
                channels=cfg.audio.channels,
                latency_ms=cfg.audio.latency_ms,
                device=cfg.audio.device,
            )
        return run(cfg, source, initial_fx=args.fx)
    except AudioBackendError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
