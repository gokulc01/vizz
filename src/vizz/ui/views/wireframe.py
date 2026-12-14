"""3D Audio-Reactive Wireframe: smoothed low-poly torus on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.math3d import project_points, rotation_matrix_xyz
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT


def _build_torus(
    u_steps: int = 12,
    v_steps: int = 8,
    major_r: float = 1.0,
    minor_r: float = 0.42,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Build low-poly torus vertices (~96), normals, edge pairs, and periodic (u, v)."""
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []
    u_angles: list[float] = []
    v_angles: list[float] = []

    for i in range(u_steps):
        u = (2.0 * math.pi * i) / u_steps
        cu, su = math.cos(u), math.sin(u)
        for j in range(v_steps):
            v = (2.0 * math.pi * j) / v_steps
            cv, sv = math.cos(v), math.sin(v)
            r = major_r + minor_r * cv
            verts.append((r * cu, r * su, minor_r * sv))
            norms.append((cv * cu, cv * su, sv))
            u_angles.append(u)
            v_angles.append(v)

            idx = i * v_steps + j
            next_u = ((i + 1) % u_steps) * v_steps + j
            next_v = i * v_steps + ((j + 1) % v_steps)
            edges.append((idx, next_u))
            edges.append((idx, next_v))

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(edges, dtype=np.int32),
        np.asarray(u_angles, dtype=np.float32),
        np.asarray(v_angles, dtype=np.float32),
    )


class WireframeView:
    """Renders a jitter-free, audio-reactive 3D torus wireframe on BrailleCanvas."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._canvas = BrailleCanvas(width, height)
        self._verts, self._norms, self._edges, u_ang, v_ang = _build_torus()
        self._edge_a: NDArray[np.int32] = self._edges[:, 0]
        self._edge_b: NDArray[np.int32] = self._edges[:, 1]

        # Precomputed periodic toroidal harmonic coordinates (zero seam discontinuity).
        self._u2: NDArray[np.float32] = (u_ang * np.float32(2.0)).astype(np.float32)
        self._cos_v: NDArray[np.float32] = np.cos(v_ang).astype(np.float32)

        num_v = len(self._verts)
        num_e = len(self._edges)
        self._displaced: NDArray[np.float32] = np.zeros((num_v, 3), dtype=np.float32)
        self._cam_pts: NDArray[np.float32] = np.zeros((num_v, 3), dtype=np.float32)
        self._disp: NDArray[np.float32] = np.zeros(num_v, dtype=np.float32)
        self._ripple: NDArray[np.float32] = np.zeros(num_v, dtype=np.float32)
        self._work_e: NDArray[np.float32] = np.zeros(num_e, dtype=np.float32)
        self._fg_arr: NDArray[np.int16] = np.zeros(num_e, dtype=np.int16)

        self._angle_x = 0.5
        self._angle_y = 0.0
        self._angle_z = 0.2
        self._ripple_phase = 0.0
        self._ang_speed = 1.0

        self._smooth_bass = 0.0
        self._smooth_mid = 0.0
        self._smooth_treble = 0.0
        self._smooth_beat = 0.0

    def render(
        self,
        grid: CellGrid,
        *,
        bass: float,
        mid: float,
        treble: float,
        beat_intensity: float,
        beat_triggered: bool = False,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Smoothly displace, rotate, project, and rasterize torus edges."""
        _ = lut
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        dt_safe = min(0.1, max(0.0, float(dt)))
        bass_c = min(1.0, max(0.0, float(bass)))
        mid_c = min(1.0, max(0.0, float(mid)))
        treble_c = min(1.0, max(0.0, float(treble)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))
        if beat_triggered:
            beat_c = max(beat_c, 0.9)

        # Asymmetric dt-normalized audio envelopes (fast attack, smooth release).
        atk = 1.0 - math.exp(-16.0 * dt_safe)
        rel_low = 1.0 - math.exp(-5.5 * dt_safe)
        rel_hi = 1.0 - math.exp(-7.5 * dt_safe)

        self._smooth_bass += (atk if bass_c > self._smooth_bass else rel_low) * (
            bass_c - self._smooth_bass
        )
        self._smooth_beat += (atk if beat_c > self._smooth_beat else rel_low) * (
            beat_c - self._smooth_beat
        )
        self._smooth_mid += (atk if mid_c > self._smooth_mid else rel_hi) * (
            mid_c - self._smooth_mid
        )
        self._smooth_treble += (atk if treble_c > self._smooth_treble else rel_hi) * (
            treble_c - self._smooth_treble
        )

        if animate:
            target_speed = 1.0 + 1.8 * self._smooth_mid + 1.1 * self._smooth_treble
            self._ang_speed += rel_hi * (target_speed - self._ang_speed)
            self._angle_x += dt_safe * 0.65 * self._ang_speed
            self._angle_y += dt_safe * 1.05 * self._ang_speed
            self._angle_z += dt_safe * 0.35 * self._ang_speed
            self._ripple_phase += dt_safe * (2.2 + 3.0 * self._smooth_mid)

        # Coherent periodic toroidal harmonic displacement in-place.
        np.subtract(self._u2, np.float32(self._ripple_phase), out=self._ripple)
        np.sin(self._ripple, out=self._ripple)
        np.multiply(self._ripple, self._cos_v, out=self._ripple)
        np.multiply(self._ripple, np.float32(0.16 * self._smooth_treble), out=self._ripple)

        base_disp = np.float32(0.32 * self._smooth_bass + 0.38 * self._smooth_beat)
        np.add(self._ripple, base_disp, out=self._disp)

        np.multiply(self._norms, self._disp[:, None], out=self._displaced)
        np.add(self._verts, self._displaced, out=self._displaced)

        rot = rotation_matrix_xyz(self._angle_x, self._angle_y, self._angle_z)
        np.matmul(self._displaced, rot.T, out=self._cam_pts)
        self._cam_pts[:, 2] += np.float32(
            3.25 - 0.25 * self._smooth_bass - 0.18 * self._smooth_beat
        )

        px, py, depth_norm, _ = project_points(
            self._cam_pts,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=min(sub_w, sub_h) * 0.95,
            near_z=0.5,
            far_z=5.0,
        )

        a_idx = self._edge_a
        b_idx = self._edge_b
        np.add(depth_norm[a_idx], depth_norm[b_idx], out=self._work_e)
        np.multiply(self._work_e, np.float32(-0.275), out=self._work_e)
        np.add(
            self._work_e,
            np.float32(0.80 + 0.22 * self._smooth_beat),
            out=self._work_e,
        )
        np.clip(self._work_e, np.float32(0.0), np.float32(1.0), out=self._work_e)
        np.multiply(self._work_e, np.float32(PALETTE_SIZE - 1), out=self._work_e)
        np.rint(self._work_e, out=self._work_e)
        np.copyto(self._fg_arr, self._work_e, casting="unsafe")

        self._canvas.draw_lines(px[a_idx], py[a_idx], px[b_idx], py[b_idx], self._fg_arr)
        self._canvas.blit_to(grid, row_offset=row_offset)
