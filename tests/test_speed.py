"""Unit tests for live speed keybindings, --speed CLI flag, and 3.0x physics stability."""

from __future__ import annotations

import io

import numpy as np
import pytest

from vizz.config import RuntimeState
from vizz.main import _apply_actions, parse_args
from vizz.ui.input import KEY_MAP, Action
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import ThemeLUT, get_theme
from vizz.ui.views.lorenz import LorenzView
from vizz.ui.views.mesh_grid import MeshGridView
from vizz.ui.views.orbital import OrbitalHarmonicsView


def test_speed_keybindings_and_clamping() -> None:
    """Verify ',' and '.' map to speed down/up and clamp cleanly to [0.2, 3.0]."""
    assert KEY_MAP[","] is Action.SPEED_DOWN
    assert KEY_MAP["."] is Action.SPEED_UP

    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    renderer = FrameRenderer(stream=io.BytesIO())
    state = RuntimeState()
    assert state.speed == 1.0

    _apply_actions([Action.SPEED_UP], state, lut, 39, renderer)
    assert state.speed == 1.1
    _apply_actions([Action.SPEED_DOWN, Action.SPEED_DOWN], state, lut, 39, renderer)
    assert state.speed == 0.9

    _apply_actions([Action.SPEED_DOWN] * 50, state, lut, 39, renderer)
    assert state.speed == RuntimeState.MIN_SPEED == 0.2

    _apply_actions([Action.SPEED_UP] * 50, state, lut, 39, renderer)
    assert state.speed == RuntimeState.MAX_SPEED == 3.0


def test_cli_speed_valid_and_out_of_range(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --speed 1.5 parses cleanly and out-of-range values exit non-zero."""
    args = parse_args(["--speed", "1.5"])
    assert args.speed == 1.5

    for bad in ("0", "99", "0.1", "3.5"):
        with pytest.raises(SystemExit) as exc_info:
            parse_args(["--speed", bad])
        assert exc_info.value.code != 0
        captured = capsys.readouterr()
        assert "--speed must be between" in captured.err


def test_physics_views_stable_at_speed_extremes() -> None:
    """Run mesh_grid, lorenz, and orbital for 220 frames at 0.2x and 3.0x under extreme audio."""
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    chroma = np.ones(12, dtype=np.float32)

    for speed in (0.2, 3.0):
        sim_dt = speed / 60.0
        mesh = MeshGridView(width=120, height=39)
        lorenz = LorenzView(width=120, height=39)
        orbital = OrbitalHarmonicsView(width=120, height=39)

        for _ in range(220):
            grid.clear()
            mesh.render(
                grid,
                bass=1.0,
                mid=1.0,
                treble=1.0,
                beat_triggered=True,
                beat_intensity=1.0,
                lut=lut,
                dt=sim_dt,
                row_offset=1,
                animate=True,
            )
            assert np.all(np.isfinite(mesh._u_curr))

            grid.clear()
            lorenz.render(
                grid,
                bass=1.0,
                mid=1.0,
                treble=1.0,
                beat_intensity=1.0,
                lut=lut,
                dt=sim_dt,
                row_offset=1,
                animate=True,
            )
            assert np.all(np.isfinite(lorenz._trail))

            grid.clear()
            orbital.render(
                grid,
                bass=1.0,
                treble=1.0,
                beat_triggered=True,
                beat_intensity=1.0,
                chroma=chroma,
                lut=lut,
                dt=sim_dt,
                row_offset=1,
                animate=True,
            )
            assert np.all(np.isfinite(orbital._pos))
            assert np.all(np.isfinite(orbital._vel))


def test_toggle_hud_keybinding_and_render() -> None:
    """Verify 'v'/'V' toggles show_hud and leaves row 0 blank when disabled."""
    assert KEY_MAP["v"] is Action.TOGGLE_HUD
    assert KEY_MAP["V"] is Action.TOGGLE_HUD

    from vizz.audio.mock import MockAudioSource
    from vizz.config import VisualMode
    from vizz.dsp import (
        AudioMetricsProcessor,
        FFTProcessor,
        SpectrumSmoother,
        VectorscopeProcessor,
        WaveformProcessor,
    )
    from vizz.main import render_mode_frame
    from vizz.ui.views import ViewRegistry

    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    renderer = FrameRenderer(stream=io.BytesIO())
    views = ViewRegistry(width=120, height=39)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=120)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono = SpectrumSmoother(num_bins=120, channels=1)
    stereo = SpectrumSmoother(num_bins=120, channels=2)
    wave = WaveformProcessor(width=240)
    vec = VectorscopeProcessor(max_points=1024)
    window = MockAudioSource(sample_rate=48_000, channels=2, signal="multi").read(2048)

    state = RuntimeState(mode=VisualMode.KALEIDOSCOPE)
    assert state.show_hud is True
    render_mode_frame(
        VisualMode.KALEIDOSCOPE,
        grid=grid,
        sample_window=window,
        fft_proc=fft_proc,
        metrics_proc=metrics_proc,
        mono_smoother=mono,
        stereo_smoother=stereo,
        wave_proc=wave,
        vector_proc=vec,
        views=views,
        lut=lut,
        state=state,
        backend_name="mock",
        dt=1.0 / 60.0,
    )
    assert "theme:" in "".join(grid.chars[0])

    _apply_actions([Action.TOGGLE_HUD], state, lut, 39, renderer)
    assert state.show_hud is False
    render_mode_frame(
        VisualMode.KALEIDOSCOPE,
        grid=grid,
        sample_window=window,
        fft_proc=fft_proc,
        metrics_proc=metrics_proc,
        mono_smoother=mono,
        stereo_smoother=stereo,
        wave_proc=wave,
        vector_proc=vec,
        views=views,
        lut=lut,
        state=state,
        backend_name="mock",
        dt=1.0 / 60.0,
    )
    assert np.all(grid.chars[0] == " ")
