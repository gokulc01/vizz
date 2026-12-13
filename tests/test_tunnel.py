"""Deterministic unit tests for Infinite Wormhole Tunnel mode."""

from __future__ import annotations

import io

import numpy as np

from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views.tunnel import WormholeTunnelView


def test_tunnel_ring_recycling_wraps_and_maintains_strict_depth_order() -> None:
    num_rings = 16
    view = WormholeTunnelView(width=80, height=24, num_rings=num_rings, ring_verts=18)
    grid = CellGrid(80, 24)
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=23)

    bins = np.linspace(0.1, 0.9, 80, dtype=np.float32)
    for _ in range(240):
        view.render(
            grid,
            bins,
            bass=0.6,
            mid=0.5,
            treble=0.4,
            beat_intensity=0.8,
            lut=lut,
            dt=0.05,
        )
        depths = view.ordered_ring_depths()
        assert len(depths) == num_rings
        assert all(view.z_near < z <= view.z_far for z in depths)
        assert all(depths[k] < depths[k + 1] for k in range(num_rings - 1))

        ordered = view.ordered_ring_indices()
        pairs = view.iter_longitudinal_pairs()
        assert len(pairs) == num_rings - 1
        # Longitudinal struts must never connect nearest ring back to farthest recycled ring
        assert (ordered[0], ordered[-1]) not in pairs
        assert (ordered[-1], ordered[0]) not in pairs


def test_tunnel_near_plane_clipping_and_extreme_input_stability() -> None:
    view = WormholeTunnelView(width=60, height=20)
    grid = CellGrid(60, 20)
    _, theme = get_theme("nord")
    lut = ThemeLUT(theme, height=19)

    extreme_bins = np.full(60, 100.0, dtype=np.float32)
    for _ in range(50):
        view.render(
            grid,
            extreme_bins,
            bass=1.0,
            mid=1.0,
            treble=1.0,
            beat_intensity=1.0,
            lut=lut,
            dt=0.08,
        )
    depths = view.ordered_ring_depths()
    assert np.all(np.isfinite(depths))


def test_tunnel_resize_and_smoke_across_terminal_sizes() -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    view = WormholeTunnelView(width=40, height=12)
    _, theme = get_theme("ember")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    for w, h in sizes:
        plot_h = max(1, h - 1)
        lut.rebuild(theme, plot_h)
        grid.resize(w, h)
        grid.clear()
        renderer.invalidate()

        bins = np.linspace(0.2, 0.9, w, dtype=np.float32)
        view.render(
            grid,
            bins,
            bass=0.7,
            mid=0.6,
            treble=0.5,
            beat_intensity=0.8,
            lut=lut,
            dt=1.0 / 60.0,
            row_offset=1,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload
