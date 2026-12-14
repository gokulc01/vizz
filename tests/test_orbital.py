"""Deterministic unit tests for Orbital Harmonics (12-Note Gravity Well) mode."""

from __future__ import annotations

import io

import numpy as np

from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import ThemeLUT, get_theme
from vizz.ui.views.orbital import OrbitalHarmonicsView


def test_orbital_stability_over_1200_extreme_frames() -> None:
    view = OrbitalHarmonicsView(width=80, height=24, trail_len=56)
    # 40-step warm-up should populate 40 trail points at init
    assert view.trail_count == 40
    assert np.all(np.isfinite(view.positions))

    grid = CellGrid(80, 24)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=23)
    chroma = np.ones(12, dtype=np.float32)

    for _ in range(1200):
        view.render(
            grid,
            chroma=chroma,
            bass=1.0,
            treble=1.0,
            beat_triggered=True,
            beat_intensity=1.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )

    assert view.trail_count == 56
    assert np.all(np.isfinite(view.positions))
    radii = np.sqrt(np.sum(view.positions * view.positions, axis=1))
    assert float(np.max(radii)) <= 1.26


def test_orbital_chroma_isolation_lights_active_pitch_class() -> None:
    view = OrbitalHarmonicsView(width=80, height=24)
    grid = CellGrid(80, 24)
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=23)

    chroma = np.zeros(12, dtype=np.float32)
    chroma[9] = 1.0  # A

    for _ in range(15):
        view.render(grid, chroma=chroma, bass=0.2, treble=0.2, lut=lut, dt=1.0 / 60.0)

    intensities = view.planet_intensities
    inactive_max = float(np.max(np.delete(intensities, 9)))
    assert float(intensities[9]) > inactive_max + 0.4


def test_orbital_trail_wrap_around_skips_seam() -> None:
    trail_len = 32
    view = OrbitalHarmonicsView(width=60, height=20, trail_len=trail_len)
    grid = CellGrid(60, 20)
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=19)

    for _ in range(50):
        view.render(grid, bass=0.5, treble=0.3, lut=lut, dt=1.0 / 60.0)

    assert view.trail_count == trail_len
    newest_idx = (view.trail_head - 1) % trail_len
    oldest_idx = view.trail_head % trail_len
    pairs = view.iter_trail_indices()

    assert len(pairs) == trail_len - 1
    assert (newest_idx, oldest_idx) not in pairs
    assert pairs[0][0] == oldest_idx
    assert pairs[-1][1] == newest_idx


def test_orbital_resize_and_smoke_across_terminal_sizes() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = OrbitalHarmonicsView(width=40, height=12)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    chroma = np.zeros(12, dtype=np.float32)
    chroma[0] = 0.8
    chroma[4] = 0.6

    for w, h in sizes:
        plot_h = max(1, h - 1)
        lut.rebuild(theme, plot_h)
        grid.resize(w, h)
        grid.clear()
        renderer.invalidate()

        view.render(
            grid,
            chroma=chroma,
            bass=0.6,
            treble=0.5,
            beat_triggered=True,
            beat_intensity=0.8,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload


def _sun_radius_norm(view: OrbitalHarmonicsView, bass: float = 0.0) -> float:
    scale = min(view._canvas.sub_width, view._canvas.sub_height) * 0.45
    star_r = max(1.5, (2.2 + 1.8 * bass + 0.6) * (scale / 35.0))
    return star_r / max(1.0, scale)


def test_orbital_sun_clearance_and_non_settling_in_silence() -> None:
    view = OrbitalHarmonicsView(width=120, height=40)
    grid = CellGrid(120, 40)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)

    angles_start = np.arctan2(view.positions[:, 1], view.positions[:, 0])
    min_r_seen = float("inf")

    for _ in range(600):
        view.render(
            grid,
            bass=0.0,
            treble=0.0,
            beat_triggered=False,
            beat_intensity=0.0,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        r = np.sqrt(np.sum(view.positions * view.positions, axis=1))
        min_r_seen = min(min_r_seen, float(np.min(r)))

    r_sun = _sun_radius_norm(view, bass=0.0)
    assert min_r_seen > r_sun
    assert min_r_seen >= 0.16

    pos = view.positions
    vel = view._vel
    r_final = np.sqrt(np.sum(pos * pos, axis=1))
    v_theta = np.abs(pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]) / np.maximum(1e-6, r_final)
    assert float(np.min(v_theta)) > 0.5

    angles_end = np.arctan2(pos[:, 1], pos[:, 0])
    assert not np.allclose(angles_start, angles_end, atol=1e-2)


def test_orbital_beat_surge_and_silence_recovery_at_1x_and_3x_speed() -> None:
    grid = CellGrid(120, 40)
    _, theme = get_theme("synthwave")
    lut = ThemeLUT(theme, height=39)
    chroma = np.ones(12, dtype=np.float32)

    for speed in (1.0, 3.0):
        view = OrbitalHarmonicsView(width=120, height=40)
        dt = speed / 60.0
        min_r_seen = float("inf")

        for _ in range(300):
            view.render(
                grid,
                chroma=chroma,
                bass=1.0,
                treble=1.0,
                beat_triggered=True,
                beat_intensity=1.0,
                lut=lut,
                dt=dt,
                row_offset=1,
            )
            assert np.all(np.isfinite(view.positions))
            r = np.sqrt(np.sum(view.positions * view.positions, axis=1))
            assert float(np.max(r)) <= 1.26
            min_r_seen = min(min_r_seen, float(np.min(r)))

        for _ in range(300):
            view.render(
                grid,
                bass=0.0,
                treble=0.0,
                beat_triggered=False,
                beat_intensity=0.0,
                lut=lut,
                dt=dt,
                row_offset=1,
            )
            assert np.all(np.isfinite(view.positions))
            r = np.sqrt(np.sum(view.positions * view.positions, axis=1))
            assert float(np.max(r)) <= 1.26
            min_r_seen = min(min_r_seen, float(np.min(r)))

        r_sun = _sun_radius_norm(view, bass=1.0)
        assert min_r_seen > r_sun
        assert min_r_seen >= 0.16


def test_orbital_audio_reactivity_and_themes_smoke() -> None:
    grid = CellGrid(120, 40)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)

    v_silent = OrbitalHarmonicsView(width=120, height=40)
    v_loud = OrbitalHarmonicsView(width=120, height=40)
    chroma = np.zeros(12, dtype=np.float32)
    chroma[0] = 1.0
    chroma[7] = 0.8

    for f in range(30):
        v_silent.render(grid, bass=0.0, treble=0.0, beat_triggered=False, lut=lut, dt=1.0 / 60.0)
        v_loud.render(
            grid,
            chroma=chroma,
            bass=0.9,
            treble=0.8,
            beat_triggered=(f % 6 == 0),
            beat_intensity=0.9,
            lut=lut,
            dt=1.0 / 60.0,
        )

    assert float(np.max(np.abs(v_loud.positions - v_silent.positions))) > 0.05

    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)
    for theme_name in ("cyberpunk", "synthwave", "rgb_loop"):
        _, th = get_theme(theme_name)
        t_lut = ThemeLUT(th, height=11)
        for w, h in ((40, 12), (120, 40), (200, 50)):
            t_lut.rebuild(th, max(1, h - 1))
            t_lut.update(1.0 / 60.0)
            grid.resize(w, h)
            grid.clear()
            renderer.invalidate()
            v_loud.render(
                grid,
                chroma=chroma,
                bass=0.7,
                treble=0.6,
                beat_triggered=True,
                beat_intensity=0.8,
                lut=t_lut,
                dt=1.0 / 60.0,
                row_offset=1,
            )
            payload = renderer.render(grid, t_lut)
            assert len(payload) > 0
