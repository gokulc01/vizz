"""Infinite Wormhole Tunnel 3D visualization mode on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from visualizer.ui.canvas import BrailleCanvas
from visualizer.ui.math3d import project_clipped_segment, project_points
from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import ThemeLUT


class WormholeTunnelView:
    """Curving, infinitely receding wireframe tunnel of FFT-sculpted concentric rings."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        num_rings: int = 16,
        ring_verts: int = 18,
    ) -> None:
        self._num_rings = max(4, num_rings)
        self._ring_verts = max(8, ring_verts)
        self._canvas = BrailleCanvas(width, height)

        self._z_near = 0.45
        self._z_far = 12.0
        self._span_z = self._z_far - self._z_near

        # Preallocated ring state buffers (circular buffer ordered from near_idx)
        dz = self._span_z / self._num_rings
        self._ring_z: NDArray[np.float32] = np.linspace(
            self._z_near + dz,
            self._z_far,
            self._num_rings,
            dtype=np.float32,
        )
        self._ring_twist: NDArray[np.float32] = np.zeros(self._num_rings, dtype=np.float32)
        self._ring_deform: NDArray[np.float32] = np.zeros(
            (self._num_rings, self._ring_verts),
            dtype=np.float32,
        )
        self._near_idx = 0

        # Preallocated geometry & projection scratch buffers
        self._base_angles: NDArray[np.float32] = np.linspace(
            0.0,
            2.0 * math.pi,
            self._ring_verts,
            endpoint=False,
            dtype=np.float32,
        )
        self._verts_3d: NDArray[np.float32] = np.zeros(
            (self._num_rings, self._ring_verts, 3),
            dtype=np.float32,
        )
        self._angles_buf: NDArray[np.float32] = np.zeros(self._ring_verts, dtype=np.float32)
        self._radii_buf: NDArray[np.float32] = np.zeros(self._ring_verts, dtype=np.float32)
        self._cos_buf: NDArray[np.float32] = np.zeros(self._ring_verts, dtype=np.float32)
        self._sin_buf: NDArray[np.float32] = np.zeros(self._ring_verts, dtype=np.float32)
        self._bin_sample_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)

        self._curve_phase = 0.0
        self._twist_acc = 0.0
        self._twist_vel = 0.0

    @property
    def z_near(self) -> float:
        return self._z_near

    @property
    def z_far(self) -> float:
        return self._z_far

    def ordered_ring_indices(self) -> list[int]:
        """Return ring buffer indices ordered strictly from nearest to farthest."""
        return [(self._near_idx + k) % self._num_rings for k in range(self._num_rings)]

    def ordered_ring_depths(self) -> list[float]:
        """Return ordered ring Z depths from nearest to farthest."""
        return [float(self._ring_z[idx]) for idx in self.ordered_ring_indices()]

    def iter_longitudinal_pairs(self) -> list[tuple[int, int]]:
        """Return consecutive (near_ring, next_ring) pairs without wrap-around seam."""
        ordered = self.ordered_ring_indices()
        return [(ordered[k], ordered[k + 1]) for k in range(len(ordered) - 1)]

    def _stamp_fft_profile(self, ring_idx: int, bins: NDArray[object]) -> None:
        """Stamp symmetric/mirrored log-binned FFT magnitudes onto a recycled far ring."""
        n = len(bins)
        deform = self._ring_deform[ring_idx]
        if n == 0:
            deform.fill(0.0)
            return

        half_v = self._ring_verts // 2 + (self._ring_verts % 2)
        if self._bin_sample_idx.shape[0] != half_v or (
            n > 1 and self._bin_sample_idx[-1] >= n
        ):
            self._bin_sample_idx = np.linspace(0, max(0, n - 1), half_v, dtype=np.intp)

        half_vals = np.clip(np.asarray(bins, dtype=np.float32)[self._bin_sample_idx], 0.0, 1.0)
        for v in range(self._ring_verts):
            mirror_i = v if v < half_v else (self._ring_verts - 1 - v)
            mirror_i = min(half_v - 1, max(0, mirror_i))
            deform[v] = half_vals[mirror_i]

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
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
        """Advance tunnel rings, curve flight path, project, and render back-to-front."""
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

        if animate:
            dt_safe = min(0.1, max(0.0, dt))
            z_speed = 4.2 + 9.5 * beat_c
            self._ring_z -= np.float32(dt_safe * z_speed)

            self._curve_phase += dt_safe * (0.85 + 1.4 * mid_c)
            self._twist_vel = max(self._twist_vel * 0.88, 0.35 + 2.2 * beat_c)
            self._twist_acc += dt_safe * self._twist_vel

            # Recycle any rings that crossed z_near cleanly to z_far
            recycled = 0
            while self._ring_z[self._near_idx] <= self._z_near and recycled < self._num_rings:
                idx = self._near_idx
                self._ring_z[idx] += np.float32(self._span_z)
                if self._ring_z[idx] <= self._z_near:
                    self._ring_z[idx] = np.float32(self._z_far)
                self._ring_twist[idx] = np.float32(self._twist_acc)
                self._stamp_fft_profile(idx, bins)
                self._near_idx = (self._near_idx + 1) % self._num_rings
                recycled += 1

        # Build 3D vertices for all rings
        aperture = 1.25 + 0.35 * bass_c
        bend_x = math.sin(self._curve_phase) * (1.8 + 1.6 * mid_c)
        bend_y = math.cos(self._curve_phase * 0.73) * (1.2 + 1.1 * mid_c)

        angles = self._angles_buf
        radii = self._radii_buf
        cos_a = self._cos_buf
        sin_a = self._sin_buf
        for r in range(self._num_rings):
            z_val = float(self._ring_z[r])
            z_frac = min(1.0, max(0.0, z_val / self._z_far))
            curve_weight = z_frac * z_frac
            cx = bend_x * curve_weight
            cy = bend_y * curve_weight

            np.add(self._base_angles, self._ring_twist[r], out=angles)
            np.multiply(self._ring_deform[r], np.float32(0.85), out=radii)
            radii += np.float32(aperture)
            np.cos(angles, out=cos_a)
            np.sin(angles, out=sin_a)
            np.multiply(radii, cos_a, out=self._verts_3d[r, :, 0])
            self._verts_3d[r, :, 0] += np.float32(cx)
            np.multiply(radii, sin_a, out=self._verts_3d[r, :, 1])
            self._verts_3d[r, :, 1] += np.float32(cy)
            self._verts_3d[r, :, 2] = z_val

        flat_verts = self._verts_3d.reshape(-1, 3)
        fov_scale = min(sub_w, sub_h) * 0.92
        px, py, depth_norm, visible = project_points(
            flat_verts,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=fov_scale,
            near_z=self._z_near,
            far_z=self._z_far,
        )

        px_r = px.reshape(self._num_rings, self._ring_verts)
        py_r = py.reshape(self._num_rings, self._ring_verts)
        depth_r = depth_norm.reshape(self._num_rings, self._ring_verts)
        vis_r = visible.reshape(self._num_rings, self._ring_verts)

        ordered = self.ordered_ring_indices()
        fg_highlight = 0.28 * treble_c

        # Render back-to-front (farthest ring -> nearest ring)
        for k in range(self._num_rings - 1, -1, -1):
            r0 = ordered[k]
            d0 = float(depth_r[r0, 0])
            # Distance fog: dim at vanishing point, vivid in foreground
            ring_bright = (1.0 - 0.82 * d0) + fg_highlight * (1.0 - d0)
            fg_idx = lut.quantize_level(min(1.0, max(0.06, ring_bright)))

            # Longitudinal struts from r0 (farther) -> r_nearer (closer)
            if k > 0:
                r_nearer = ordered[k - 1]
                for v in range(0, self._ring_verts, 2):
                    if vis_r[r0, v] and vis_r[r_nearer, v]:
                        x0, y0 = int(px_r[r0, v]), int(py_r[r0, v])
                        x1, y1 = int(px_r[r_nearer, v]), int(py_r[r_nearer, v])
                        if not (
                            (x0 < 0 and x1 < 0)
                            or (x0 >= sub_w and x1 >= sub_w)
                            or (y0 < 0 and y1 < 0)
                            or (y0 >= sub_h and y1 >= sub_h)
                        ):
                            self._canvas.draw_line(x0, y0, x1, y1, fg_idx)
                    elif vis_r[r0, v] or vis_r[r_nearer, v]:
                        seg = project_clipped_segment(
                            self._verts_3d[r0, v],
                            self._verts_3d[r_nearer, v],
                            sub_w=sub_w,
                            sub_h=sub_h,
                            fov_scale=fov_scale,
                            near_z=self._z_near,
                        )
                        if seg is not None:
                            self._canvas.draw_line(*seg, fg_idx)

            # Concentric ring perimeter
            for v in range(self._ring_verts):
                vn = (v + 1) % self._ring_verts
                if vis_r[r0, v] and vis_r[r0, vn]:
                    x0, y0 = int(px_r[r0, v]), int(py_r[r0, v])
                    x1, y1 = int(px_r[r0, vn]), int(py_r[r0, vn])
                    if not (
                        (x0 < 0 and x1 < 0)
                        or (x0 >= sub_w and x1 >= sub_w)
                        or (y0 < 0 and y1 < 0)
                        or (y0 >= sub_h and y1 >= sub_h)
                    ):
                        self._canvas.draw_line(x0, y0, x1, y1, fg_idx)
                elif vis_r[r0, v] or vis_r[r0, vn]:
                    seg = project_clipped_segment(
                        self._verts_3d[r0, v],
                        self._verts_3d[r0, vn],
                        sub_w=sub_w,
                        sub_h=sub_h,
                        fov_scale=fov_scale,
                        near_z=self._z_near,
                    )
                    if seg is not None:
                        self._canvas.draw_line(*seg, fg_idx)

        self._canvas.blit_to(grid, row_offset=row_offset)
