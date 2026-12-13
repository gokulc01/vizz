"""3D Audio-Reactive Wireframe: low-poly torus driven by 3-band energy & beats."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from visualizer.ui.canvas import BrailleCanvas
from visualizer.ui.math3d import project_points, rotation_matrix_xyz
from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import PALETTE_SIZE, ThemeLUT


def _build_torus(
    u_steps: int = 12,
    v_steps: int = 8,
    major_r: float = 1.0,
    minor_r: float = 0.42,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int32]]:
    """Build low-poly torus vertices (~96), surface normals, and edge index pairs."""
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []

    for i in range(u_steps):
        u = (2.0 * math.pi * i) / u_steps
        cu, su = math.cos(u), math.sin(u)
        for j in range(v_steps):
            v = (2.0 * math.pi * j) / v_steps
            cv, sv = math.cos(v), math.sin(v)
            r = major_r + minor_r * cv
            verts.append((r * cu, r * su, minor_r * sv))
            norms.append((cv * cu, cv * su, sv))

            idx = i * v_steps + j
            next_u = ((i + 1) % u_steps) * v_steps + j
            next_v = i * v_steps + ((j + 1) % v_steps)
            edges.append((idx, next_u))
            edges.append((idx, next_v))

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(edges, dtype=np.int32),
    )


class WireframeView:
    """Renders an audio-reactive 3D low-poly torus wireframe on BrailleCanvas."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._canvas = BrailleCanvas(width, height)
        self._verts, self._norms, self._edges = _build_torus()
        self._angle_x = 0.5
        self._angle_y = 0.0
        self._angle_z = 0.2
        self._phase = np.linspace(0.0, 4.0 * math.pi, len(self._verts), dtype=np.float32)

    def render(
        self,
        grid: CellGrid,
        *,
        bass: float,
        mid: float,
        treble: float,
        beat_intensity: float,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Displace, rotate, perspective-project, and rasterize torus edges."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        if animate:
            speed = 1.0 + 2.2 * mid + 1.5 * treble
            self._angle_x += dt * 0.7 * speed
            self._angle_y += dt * 1.1 * speed
            self._angle_z += dt * 0.4 * speed

        ripple = np.sin(self._phase + self._angle_y * 3.0) * (0.18 * treble)
        disp = (0.35 * bass + 0.45 * beat_intensity + ripple)[:, None]
        displaced = self._verts + self._norms * disp

        rot = rotation_matrix_xyz(self._angle_x, self._angle_y, self._angle_z)
        cam_pts = displaced @ rot.T
        cam_pts[:, 2] += 3.2

        px, py, depth_norm, _ = project_points(
            cam_pts,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=min(sub_w, sub_h) * 0.95,
            near_z=0.5,
            far_z=5.0,
        )

        a_idx = self._edges[:, 0]
        b_idx = self._edges[:, 1]
        depth_bright = np.float32(1.0) - np.float32(0.5) * (depth_norm[a_idx] + depth_norm[b_idx])
        intensity = np.clip(
            np.float32(0.25) + np.float32(0.55) * depth_bright + np.float32(0.25 * beat_intensity),
            0.0,
            1.0,
        )
        fg_arr = np.clip(
            np.rint(intensity * np.float32(PALETTE_SIZE - 1)),
            0,
            PALETTE_SIZE - 1,
        ).astype(np.int16)
        self._canvas.draw_lines(px[a_idx], py[a_idx], px[b_idx], py[b_idx], fg_arr)

        self._canvas.blit_to(grid, row_offset=row_offset)
