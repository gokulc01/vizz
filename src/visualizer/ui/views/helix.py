"""3D Double Helix (Stereo DNA) visualization mode on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from visualizer.ui.canvas import BrailleCanvas
from visualizer.ui.math3d import project_clipped_segment, project_points, rotation_matrix_xyz
from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import ThemeLUT


class DoubleHelixView:
    """Two intertwined 3D helical strands with stereo-reactive base-pair rungs."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        num_pairs: int = 44,
        turns: float = 2.2,
    ) -> None:
        self._pairs = max(12, num_pairs)
        self._turns = turns
        self._canvas = BrailleCanvas(width, height)

        n = self._pairs
        self._y_coords: NDArray[np.float32] = np.linspace(-1.35, 1.35, n, dtype=np.float32)
        self._y_norm: NDArray[np.float32] = np.linspace(0.0, 1.0, n, dtype=np.float32)
        self._theta_base: NDArray[np.float32] = np.linspace(
            0.0,
            2.0 * math.pi * turns,
            n,
            dtype=np.float32,
        )

        # Preallocated vertex & radius buffers
        self._rad_a: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._rad_b: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._theta_buf: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._cos_buf: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._sin_buf: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._wave_buf: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._points_local: NDArray[np.float32] = np.zeros((2 * n, 3), dtype=np.float32)
        self._cam_pts: NDArray[np.float32] = np.zeros((2 * n, 3), dtype=np.float32)
        self._bin_sample_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)

        # Preallocated segment tables: (n-1) strand_a + (n-1) strand_b + n rungs
        num_segs = (n - 1) * 2 + n
        seg_a = np.empty(num_segs, dtype=np.int32)
        seg_b = np.empty(num_segs, dtype=np.int32)
        seg_kind = np.empty(num_segs, dtype=np.uint8)  # 0=strand_a, 1=strand_b, 2=rung
        seg_pair = np.empty(num_segs, dtype=np.int32)

        idx = 0
        for i in range(n - 1):
            seg_a[idx] = i
            seg_b[idx] = i + 1
            seg_kind[idx] = 0
            seg_pair[idx] = i
            idx += 1
        for i in range(n - 1):
            seg_a[idx] = n + i
            seg_b[idx] = n + i + 1
            seg_kind[idx] = 1
            seg_pair[idx] = i
            idx += 1
        for i in range(n):
            seg_a[idx] = i
            seg_b[idx] = n + i
            seg_kind[idx] = 2
            seg_pair[idx] = i
            idx += 1

        self._seg_a = seg_a
        self._seg_b = seg_b
        self._seg_kind = seg_kind
        self._seg_pair = seg_pair
        self._seg_mid_z: NDArray[np.float32] = np.zeros(num_segs, dtype=np.float32)

        self._spin = 0.0
        self._breath_phase = 0.0
        self._pulse_y = 0.0

    @property
    def strand_a_radii(self) -> NDArray[np.float32]:
        """Expose current radial displacement of strand A (Left) for testing."""
        return self._rad_a

    @property
    def strand_b_radii(self) -> NDArray[np.float32]:
        """Expose current radial displacement of strand B (Right) for testing."""
        return self._rad_b

    def render(
        self,
        grid: CellGrid,
        stereo_bins: NDArray[object],
        *,
        bass: float = 0.0,
        treble: float = 0.0,
        beat_intensity: float = 0.0,
        chroma: NDArray[object] | None = None,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Compute stereo-displaced 3D helix, sort back-to-front, and rasterize."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        bass_c = min(1.0, max(0.0, bass))
        treble_c = min(1.0, max(0.0, treble))
        beat_c = min(1.0, max(0.0, beat_intensity))

        if animate:
            self._spin += max(0.0, dt) * (1.1 + 3.0 * beat_c)
            self._breath_phase += max(0.0, dt) * 1.8
            self._pulse_y = (self._pulse_y + max(0.0, dt) * (0.9 + 2.2 * beat_c)) % 1.0

        n = self._pairs
        bins_arr = np.asarray(stereo_bins, dtype=np.float32)
        num_bins = bins_arr.shape[0] if bins_arr.ndim >= 1 else 0

        if num_bins > 0:
            if self._bin_sample_idx.shape[0] != n or (
                num_bins > 1 and self._bin_sample_idx[-1] >= num_bins
            ):
                self._bin_sample_idx = np.linspace(0, max(0, num_bins - 1), n, dtype=np.intp)
            if bins_arr.ndim == 2 and bins_arr.shape[1] >= 2:
                left_vals = np.clip(bins_arr[self._bin_sample_idx, 0], 0.0, 1.0)
                right_vals = np.clip(bins_arr[self._bin_sample_idx, 1], 0.0, 1.0)
            else:
                flat = bins_arr[:, 0] if bins_arr.ndim == 2 else bins_arr
                left_vals = np.clip(flat[self._bin_sample_idx], 0.0, 1.0)
                right_vals = left_vals
        else:
            left_vals = np.zeros(n, dtype=np.float32)
            right_vals = np.zeros(n, dtype=np.float32)

        # Idle breathing + stereo L/R radial displacement
        base_r = np.float32(0.46 + 0.05 * math.sin(self._breath_phase) + 0.12 * bass_c)
        np.multiply(left_vals, np.float32(0.65), out=self._rad_a)
        self._rad_a += base_r
        np.multiply(right_vals, np.float32(0.65), out=self._rad_b)
        self._rad_b += base_r

        np.add(self._theta_base, np.float32(self._spin), out=self._theta_buf)
        np.cos(self._theta_buf, out=self._cos_buf)
        np.sin(self._theta_buf, out=self._sin_buf)
        cos_t = self._cos_buf
        sin_t = self._sin_buf

        # Strand A (0..n-1) and Strand B (n..2n-1, pi radians offset)
        np.multiply(self._rad_a, cos_t, out=self._points_local[:n, 0])
        self._points_local[:n, 1] = self._y_coords
        np.multiply(self._rad_a, sin_t, out=self._points_local[:n, 2])

        np.multiply(self._rad_b, cos_t, out=self._points_local[n:, 0])
        self._points_local[n:, 0] *= np.float32(-1.0)
        self._points_local[n:, 1] = self._y_coords
        np.multiply(self._rad_b, sin_t, out=self._points_local[n:, 2])
        self._points_local[n:, 2] *= np.float32(-1.0)

        rot = rotation_matrix_xyz(0.28, 0.0, 0.22)
        np.matmul(self._points_local, rot.T, out=self._cam_pts)
        self._cam_pts[:, 2] += np.float32(3.2)

        fov_scale = min(sub_w, sub_h) * 1.12
        near_z = 0.4
        px, py, depth_norm, visible = project_points(
            self._cam_pts,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=fov_scale,
            near_z=near_z,
            far_z=5.2,
        )

        # Painter's-order sort back-to-front by segment midpoint Z
        np.add(self._cam_pts[self._seg_a, 2], self._cam_pts[self._seg_b, 2], out=self._seg_mid_z)
        self._seg_mid_z *= np.float32(0.5)
        order = np.argsort(-self._seg_mid_z)

        chroma_tint = 0.0
        if chroma is not None and len(chroma) >= 12:
            chroma_arr = np.asarray(chroma[:12], dtype=np.float32)
            if float(np.max(chroma_arr)) > 0.05:
                chroma_tint = float(np.argmax(chroma_arr)) / 11.0

        # Precompute traveling beat energy wave along helix height
        dist_wave = np.abs(self._y_norm - self._pulse_y)
        wave_boost = np.exp(-28.0 * dist_wave * dist_wave) * (0.45 * beat_c)

        for seg_idx in order:
            a = int(self._seg_a[seg_idx])
            b = int(self._seg_b[seg_idx])
            kind = int(self._seg_kind[seg_idx])
            pair_i = int(self._seg_pair[seg_idx])

            depth_fade = 1.0 - 0.55 * float(depth_norm[a] + depth_norm[b]) * 0.5
            if kind == 2:
                # Base-pair rung tinted by chroma + treble shimmer
                rung_base = 0.30 + 0.35 * chroma_tint + 0.30 * treble_c
                intensity = min(1.0, max(0.08, rung_base * depth_fade))
            else:
                # Backbone strand with traveling beat wave
                strand_base = 0.50 if kind == 0 else 0.42
                intensity = min(
                    1.0,
                    max(0.10, (strand_base + float(wave_boost[pair_i])) * depth_fade),
                )

            fg_idx = lut.quantize_level(intensity)

            if visible[a] and visible[b]:
                x0, y0 = int(px[a]), int(py[a])
                x1, y1 = int(px[b]), int(py[b])
                if not (
                    (x0 < 0 and x1 < 0)
                    or (x0 >= sub_w and x1 >= sub_w)
                    or (y0 < 0 and y1 < 0)
                    or (y0 >= sub_h and y1 >= sub_h)
                ):
                    self._canvas.draw_line(x0, y0, x1, y1, fg_idx)
            elif visible[a] or visible[b]:
                seg = project_clipped_segment(
                    self._cam_pts[a],
                    self._cam_pts[b],
                    sub_w=sub_w,
                    sub_h=sub_h,
                    fov_scale=fov_scale,
                    near_z=near_z,
                )
                if seg is not None:
                    self._canvas.draw_line(*seg, fg_idx)

        self._canvas.blit_to(grid, row_offset=row_offset)
