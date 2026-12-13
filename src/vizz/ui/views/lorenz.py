"""3D Strange Attractor (Lorenz) visualization mode on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.math3d import project_clipped_segment, project_points, rotation_matrix_xyz
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import ThemeLUT


def _lorenz_deriv(
    x: float,
    y: float,
    z: float,
    sigma: float,
    rho: float,
    beta: float,
) -> tuple[float, float, float]:
    """Compute Lorenz system derivatives (dx/dt, dy/dt, dz/dt)."""
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return dx, dy, dz


class LorenzView:
    """Audio-reactive 3D Lorenz strange attractor rendered as a depth/age-faded trail."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        trail_len: int = 600,
    ) -> None:
        self._trail_len = max(16, trail_len)
        self._canvas = BrailleCanvas(width, height)

        self._sigma = 10.0
        self._beta = 8.0 / 3.0
        self._rho = 28.0
        self._substep_dt = 0.005

        self._state = [1.0, 1.0, 1.0]
        self._trail: NDArray[np.float32] = np.zeros((self._trail_len, 3), dtype=np.float32)
        self._centered: NDArray[np.float32] = np.zeros((self._trail_len, 3), dtype=np.float32)
        self._cam_pts: NDArray[np.float32] = np.zeros((self._trail_len, 3), dtype=np.float32)
        self._head = 0
        self._count = 0

        self._yaw = 0.4
        self._pitch = 0.25
        self._roll = 0.0
        self._ang_vel_boost = 0.0

        self.reset()

    @property
    def trail(self) -> NDArray[np.float32]:
        """Expose preallocated (N, 3) trail ring buffer for testing."""
        return self._trail

    @property
    def head(self) -> int:
        """Index of next write slot in the circular trail buffer."""
        return self._head

    @property
    def count(self) -> int:
        """Number of valid points currently stored in the trail buffer."""
        return self._count

    def reset(self) -> None:
        """Re-seed Lorenz state and warm up 100 silent RK4 steps onto the attractor."""
        self._state = [1.0, 1.0, 1.0]
        self._rho = 28.0
        self._trail.fill(0.0)
        self._head = 0
        self._count = 0
        self._ang_vel_boost = 0.0

        for _ in range(100):
            self._rk4_step(self._rho)
            self._append_point()

    def _rk4_step(self, rho: float) -> None:
        """Advance Lorenz state by one fixed RK4 substep with divergence guard."""
        x, y, z = self._state
        h = self._substep_dt
        s, b = self._sigma, self._beta

        k1x, k1y, k1z = _lorenz_deriv(x, y, z, s, rho, b)
        k2x, k2y, k2z = _lorenz_deriv(
            x + 0.5 * h * k1x, y + 0.5 * h * k1y, z + 0.5 * h * k1z, s, rho, b
        )
        k3x, k3y, k3z = _lorenz_deriv(
            x + 0.5 * h * k2x, y + 0.5 * h * k2y, z + 0.5 * h * k2z, s, rho, b
        )
        k4x, k4y, k4z = _lorenz_deriv(x + h * k3x, y + h * k3y, z + h * k3z, s, rho, b)

        nx = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        ny = y + (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        nz = z + (h / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)

        if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz)) or (
            abs(nx) > 200.0 or abs(ny) > 200.0 or abs(nz) > 200.0
        ):
            self._state = [1.0, 1.0, 1.0]
            return

        self._state[0] = nx
        self._state[1] = ny
        self._state[2] = nz

    def _append_point(self) -> None:
        """Append current Lorenz state into the circular trail buffer."""
        self._trail[self._head, 0] = self._state[0]
        self._trail[self._head, 1] = self._state[1]
        self._trail[self._head, 2] = self._state[2]
        self._head = (self._head + 1) % self._trail_len
        if self._count < self._trail_len:
            self._count += 1

    def iter_segment_indices(self) -> list[tuple[int, int]]:
        """Return ordered (idx0, idx1) segment index pairs from oldest to newest.

        Never emits the wrap-around seam between newest and oldest point.
        """
        if self._count < 2:
            return []
        start = (self._head - self._count) % self._trail_len
        pairs: list[tuple[int, int]] = []
        for age in range(self._count - 1):
            i0 = (start + age) % self._trail_len
            i1 = (i0 + 1) % self._trail_len
            pairs.append((i0, i1))
        return pairs

    def render(
        self,
        grid: CellGrid,
        *,
        bass: float = 0.0,
        mid: float = 0.0,
        treble: float = 0.0,
        beat_intensity: float = 0.0,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Integrate Lorenz trajectory, project 3D trail, and draw onto BrailleCanvas."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        bass_c = min(1.0, max(0.0, bass))
        mid_c = min(1.0, max(0.0, mid))
        treble_c = min(1.0, max(0.0, treble))
        beat_c = min(1.0, max(0.0, beat_intensity))

        # Smoothly modulate rho within safe chaotic range [24.0, 40.0]
        target_rho = min(40.0, max(24.0, 26.0 + 14.0 * bass_c))
        self._rho += 0.25 * (target_rho - self._rho)

        if animate:
            dt_safe = min(0.25, max(1e-4, float(dt)))
            substeps = max(1, min(36, int(round((4 + 8.0 * beat_c) * (dt_safe * 60.0)))))
            for _ in range(substeps):
                self._rk4_step(self._rho)
                self._append_point()

            self._ang_vel_boost = max(self._ang_vel_boost * 0.88, beat_c * 1.8)
            ang_speed = 0.55 + self._ang_vel_boost + 0.4 * mid_c
            self._yaw += dt_safe * 0.75 * ang_speed
            self._pitch += dt_safe * 0.35 * ang_speed
            self._roll += dt_safe * 0.15 * ang_speed

        n = self._count
        if n < 2:
            return

        # Center around dynamic attractor centroid (0, 0, rho - 1) and scale
        np.copyto(self._centered, self._trail)
        self._centered[:, 2] -= np.float32(self._rho - 1.0)
        np.multiply(self._centered, np.float32(0.045), out=self._centered)

        rot = rotation_matrix_xyz(self._pitch, self._yaw, self._roll)
        np.matmul(self._centered, rot.T, out=self._cam_pts)
        self._cam_pts[:, 2] += np.float32(3.1)

        fov_scale = min(sub_w, sub_h) * 1.05
        near_z = 0.4
        px, py, depth_norm, visible = project_points(
            self._cam_pts,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=fov_scale,
            near_z=near_z,
            far_z=5.5,
        )

        start = (self._head - n) % self._trail_len
        highlight = 0.20 * mid_c + 0.30 * treble_c
        denom = max(1, n - 2)

        for age in range(n - 1):
            i0 = (start + age) % self._trail_len
            i1 = (i0 + 1) % self._trail_len

            age_frac = age / denom  # 0.0 = oldest tail, 1.0 = leading head
            depth_fade = 1.0 - 0.5 * float(depth_norm[i0] + depth_norm[i1]) * 0.5
            intensity = min(
                1.0, max(0.05, (0.15 + 0.85 * (age_frac**1.3)) * depth_fade + highlight * age_frac)
            )
            fg_idx = lut.quantize_level(intensity)

            if visible[i0] and visible[i1]:
                x0, y0 = int(px[i0]), int(py[i0])
                x1, y1 = int(px[i1]), int(py[i1])
                if not (
                    (x0 < 0 and x1 < 0)
                    or (x0 >= sub_w and x1 >= sub_w)
                    or (y0 < 0 and y1 < 0)
                    or (y0 >= sub_h and y1 >= sub_h)
                ):
                    self._canvas.draw_line(x0, y0, x1, y1, fg_idx)
            elif visible[i0] or visible[i1]:
                seg = project_clipped_segment(
                    self._cam_pts[i0],
                    self._cam_pts[i1],
                    sub_w=sub_w,
                    sub_h=sub_h,
                    fov_scale=fov_scale,
                    near_z=near_z,
                )
                if seg is not None:
                    self._canvas.draw_line(*seg, fg_idx)

        self._canvas.blit_to(grid, row_offset=row_offset)
