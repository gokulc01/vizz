"""3D Circular Ripple-Physics Mesh Grid: radial drumhead on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.math3d import project_points, rotation_matrix_xyz
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT

_HUB_PROFILE: NDArray[np.float32] = np.array([1.0, 0.78, 0.42, 0.14], dtype=np.float32)
_PULSE_LEN = 6


class MeshGridView:
    """Tilted 3D circular polar wireframe driven by center-outward wave physics."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        n_rings: int = 20,
        n_spokes: int = 36,
        radius: float = 3.5,
    ) -> None:
        self._n_rings = max(6, n_rings)
        self._n_spokes = max(12, n_spokes)
        self._radius = float(radius)
        self._canvas = BrailleCanvas(width, height)

        nr = self._n_rings
        ns = self._n_spokes
        num_verts = 1 + nr * ns

        # Static circular polar coordinates on the disc x^2 + z^2 <= radius^2.
        self._verts_3d: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)
        self._cam_pts: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)

        angles = np.linspace(0.0, 2.0 * math.pi, ns, endpoint=False, dtype=np.float32)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        for ring in range(1, nr + 1):
            r_val = np.float32(self._radius * (ring / nr))
            start = 1 + (ring - 1) * ns
            end = start + ns
            self._verts_3d[start:end, 0] = r_val * cos_a
            self._verts_3d[start:end, 2] = r_val * sin_a

        # Static wireframe edge pairs: concentric ring loops + radial spokes.
        edge_a_list: list[int] = []
        edge_b_list: list[int] = []

        # Concentric ring loops.
        for ring in range(1, nr + 1):
            base = 1 + (ring - 1) * ns
            for s in range(ns):
                edge_a_list.append(base + s)
                edge_b_list.append(base + ((s + 1) % ns))

        # Radial spokes from center hub (0) to ring 1, then ring-to-ring.
        for s in range(ns):
            edge_a_list.append(0)
            edge_b_list.append(1 + s)
        for ring in range(1, nr):
            base_curr = 1 + (ring - 1) * ns
            base_next = 1 + ring * ns
            for s in range(ns):
                edge_a_list.append(base_curr + s)
                edge_b_list.append(base_next + s)

        self._edge_a: NDArray[np.int32] = np.array(edge_a_list, dtype=np.int32)
        self._edge_b: NDArray[np.int32] = np.array(edge_b_list, dtype=np.int32)

        # Map each vertex to its ring index [0..nr] for O(1) height lookup.
        self._vert_ring: NDArray[np.int32] = np.zeros(num_verts, dtype=np.int32)
        for ring in range(1, nr + 1):
            start = 1 + (ring - 1) * ns
            self._vert_ring[start : start + ns] = ring

        # 1D cylindrical radial wave PDE buffers (rings 0..nr).
        self._u_prev: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._u_curr: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._u_next: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._lap: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._vel: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._vert_h: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)

        r_idx = np.arange(1, nr, dtype=np.float32)
        # Softened cylindrical spreading (0.45 / r) keeps outer crests bold past 75% radius.
        self._inv_2r: NDArray[np.float32] = (np.float32(0.225) / r_idx).astype(np.float32)

        # Gentle absorbing sponge at outer rings + 1st-order Sommerfeld open rim.
        self._sponge: NDArray[np.float32] = np.ones(nr + 1, dtype=np.float32)
        sponge_vals = (0.92, 0.82, 0.68)
        for k, val in enumerate(sponge_vals):
            idx = nr - len(sponge_vals) + k
            if 1 <= idx < nr:
                self._sponge[idx] = np.float32(val)

        self._yaw: float = 0.35
        self._bass_phase: float = 0.0
        self._bass_smooth: float = 0.0
        self._beat_cooldown: int = 0
        self._pulse_frames: int = 0
        self._pulse_amp: float = 0.0

    def reset(self) -> None:
        """Reset wave height-field buffers to a flat resting membrane."""
        self._u_prev.fill(0.0)
        self._u_curr.fill(0.0)
        self._u_next.fill(0.0)
        self._vert_h.fill(0.0)
        self._bass_smooth = 0.0
        self._pulse_frames = 0
        self._pulse_amp = 0.0

    def _step_radial_pde(self, *, dt: float, c2: float = 0.15, base_damp: float = 0.955) -> None:
        """Advance cylindrical 1D radial wave PDE by one CFL-stable step."""
        dt_norm = min(2.0, max(0.25, dt * 60.0))
        damp = np.float32(base_damp**dt_norm)
        c2_f = np.float32(c2)
        c_dt = np.float32(min(0.9, math.sqrt(c2) * dt_norm))

        curr = self._u_curr
        prev = self._u_prev
        nxt = self._u_next

        # Center hub (r = 0) with symmetric Neumann reflection (no extra attenuation).
        lap0 = np.float32(2.0) * (curr[1] - curr[0])
        vel0 = (curr[0] - prev[0]) * damp
        nxt[0] = curr[0] + vel0 + c2_f * lap0

        # Interior rings (1..nr-1): u_rr + (0.45 / r) * u_r.
        c_in = curr[1:-1]
        p_in = prev[1:-1]
        l_in = self._lap[1:-1]
        v_in = self._vel[1:-1]

        np.subtract(curr[2:], curr[:-2], out=l_in)
        np.multiply(l_in, self._inv_2r, out=l_in)
        np.add(l_in, curr[2:], out=l_in)
        np.add(l_in, curr[:-2], out=l_in)
        np.multiply(c_in, np.float32(2.0), out=v_in)
        np.subtract(l_in, v_in, out=l_in)

        np.subtract(c_in, p_in, out=v_in)
        np.multiply(v_in, damp, out=v_in)
        np.add(c_in, v_in, out=nxt[1:-1])
        np.multiply(l_in, c2_f, out=l_in)
        np.add(nxt[1:-1], l_in, out=nxt[1:-1])
        np.multiply(nxt[1:-1], self._sponge[1:-1], out=nxt[1:-1])

        # 1st-order Sommerfeld radiation boundary at outer rim (no inward reflection).
        nxt[-1] = (curr[-1] - c_dt * (curr[-1] - curr[-2])) * np.float32(0.94)
        np.clip(nxt, np.float32(-1.6), np.float32(1.6), out=nxt)

        self._u_prev, self._u_curr, self._u_next = self._u_curr, self._u_next, self._u_prev

    def render(
        self,
        grid: CellGrid,
        *,
        bass: float = 0.0,
        mid: float = 0.0,
        treble: float = 0.0,
        beat_triggered: bool = False,
        beat_intensity: float = 0.0,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Step center-outward ripple physics and render circular 3D wireframe."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        bass_c = min(1.0, max(0.0, float(bass)))
        mid_c = min(1.0, max(0.0, float(mid)))
        treble_c = min(1.0, max(0.0, float(treble)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))
        dt_c = min(0.25, max(0.0, float(dt)))

        if animate:
            if self._beat_cooldown > 0:
                self._beat_cooldown -= 1

            self._bass_smooth += 0.25 * (bass_c - self._bass_smooth)

            # Smooth 6-frame half-sine beat pulse + continuous bass swell over inner rings 0..3.
            if beat_triggered and self._beat_cooldown == 0:
                self._pulse_frames = _PULSE_LEN
                self._pulse_amp = 0.65 + 0.65 * max(bass_c, beat_c)
                self._beat_cooldown = 8

            hub_delta = 0.0
            if self._pulse_frames > 0:
                step_idx = _PULSE_LEN - self._pulse_frames
                env = math.sin(math.pi * (step_idx + 0.5) / _PULSE_LEN)
                hub_delta += 0.17 * self._pulse_amp * env
                self._pulse_frames -= 1

            if self._bass_smooth > 0.05:
                self._bass_phase += dt_c * (5.5 + 6.5 * self._bass_smooth)
                hub_delta += 0.055 * self._bass_smooth * math.sin(self._bass_phase)

            if hub_delta != 0.0:
                self._u_curr[:4] += _HUB_PROFILE * np.float32(hub_delta)
                np.clip(self._u_curr[:4], np.float32(-1.6), np.float32(1.6), out=self._u_curr[:4])

            substeps = max(1, min(4, math.ceil(dt_c * 60.0)))
            sub_dt = dt_c / substeps
            for _ in range(substeps):
                self._step_radial_pde(dt=sub_dt)
            self._yaw += dt_c * (0.16 + 0.55 * mid_c + 0.20 * beat_c)

        # Broadcast radial heights to circular mesh vertices in-place.
        np.take(self._u_curr, self._vert_ring, out=self._vert_h)
        np.multiply(self._vert_h, np.float32(1.25), out=self._verts_3d[:, 1])

        pitch = 0.56 - 0.07 * bass_c
        rot = rotation_matrix_xyz(pitch, self._yaw, 0.0)
        np.matmul(self._verts_3d, rot.T, out=self._cam_pts)
        self._cam_pts[:, 2] += np.float32(7.6 - 0.45 * beat_c)
        self._cam_pts[:, 1] -= np.float32(0.08)

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        fov_scale = min(sub_w, sub_h * 1.15) * 1.18
        px, py, depth_norm, visible = project_points(
            self._cam_pts,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=fov_scale,
            near_z=0.5,
            far_z=12.5,
            aspect_y=1.0,
            center_y_frac=0.52,
        )

        ea = self._edge_a
        eb = self._edge_b
        edge_vis = visible[ea] & visible[eb]
        if np.any(edge_vis):
            va = ea[edge_vis]
            vb = eb[edge_vis]
            mid_depth = 0.5 * (depth_norm[va] + depth_norm[vb])
            order = np.argsort(-mid_depth)
            va_s = va[order]
            vb_s = vb[order]

            crest = np.maximum(np.abs(self._vert_h[va_s]), np.abs(self._vert_h[vb_s]))
            level = np.clip(
                0.24 + 0.62 * crest + 0.22 * treble_c - 0.20 * mid_depth[order],
                0.08,
                1.0,
            )
            fg_arr = np.clip(
                np.rint(level * (PALETTE_SIZE - 1)),
                0,
                PALETTE_SIZE - 1,
            ).astype(np.int16)
            _ = lut  # Active theme is applied via BrailleCanvas palette indices during emit.
            self._canvas.draw_lines(px[va_s], py[va_s], px[vb_s], py[vb_s], fg_arr)

        self._canvas.blit_to(grid, row_offset=row_offset)
