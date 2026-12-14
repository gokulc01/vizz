"""Infinite Wormhole Tunnel 3D visualization mode on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.math3d import project_clipped_segment, project_points
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import ThemeLUT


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
        self._angles_2d: NDArray[np.float32] = np.zeros(
            (self._num_rings, self._ring_verts), dtype=np.float32
        )
        self._radii_2d: NDArray[np.float32] = np.zeros(
            (self._num_rings, self._ring_verts), dtype=np.float32
        )
        self._cos_2d: NDArray[np.float32] = np.zeros(
            (self._num_rings, self._ring_verts), dtype=np.float32
        )
        self._sin_2d: NDArray[np.float32] = np.zeros(
            (self._num_rings, self._ring_verts), dtype=np.float32
        )
        self._z_frac_1d: NDArray[np.float32] = np.zeros(self._num_rings, dtype=np.float32)
        self._cx_1d: NDArray[np.float32] = np.zeros(self._num_rings, dtype=np.float32)
        self._cy_1d: NDArray[np.float32] = np.zeros(self._num_rings, dtype=np.float32)
        self._bin_sample_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)

        half_v = self._ring_verts // 2 + (self._ring_verts % 2)
        self._mirror_idx: NDArray[np.intp] = np.array(
            [
                min(half_v - 1, max(0, v if v < half_v else (self._ring_verts - 1 - v)))
                for v in range(self._ring_verts)
            ],
            dtype=np.intp,
        )

        # Preallocated batched edge index & color arrays (back-to-front order).
        self._perim_v0: NDArray[np.int32] = np.arange(self._ring_verts, dtype=np.int32)
        self._perim_v1: NDArray[np.int32] = (self._perim_v0 + 1) % self._ring_verts
        self._strut_v: NDArray[np.int32] = np.arange(0, self._ring_verts, 2, dtype=np.int32)
        max_edges = self._num_rings * self._ring_verts + (self._num_rings - 1) * int(
            self._strut_v.shape[0]
        )
        self._edge_a: NDArray[np.int32] = np.zeros(max_edges, dtype=np.int32)
        self._edge_b: NDArray[np.int32] = np.zeros(max_edges, dtype=np.int32)
        self._edge_fg: NDArray[np.int16] = np.zeros(max_edges, dtype=np.int16)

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
        if self._bin_sample_idx.shape[0] != half_v or (n > 1 and self._bin_sample_idx[-1] >= n):
            self._bin_sample_idx = np.linspace(0, max(0, n - 1), half_v, dtype=np.intp)

        half_vals = np.clip(np.asarray(bins, dtype=np.float32)[self._bin_sample_idx], 0.0, 1.0)
        np.copyto(deform, half_vals[self._mirror_idx])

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

        # Build 3D vertices for all rings in one vectorized (R, V) NumPy pass.
        aperture = 1.25 + 0.35 * bass_c
        bend_x = math.sin(self._curve_phase) * (1.8 + 1.6 * mid_c)
        bend_y = math.cos(self._curve_phase * 0.73) * (1.2 + 1.1 * mid_c)

        np.divide(self._ring_z, np.float32(self._z_far), out=self._z_frac_1d)
        np.clip(self._z_frac_1d, np.float32(0.0), np.float32(1.0), out=self._z_frac_1d)
        np.multiply(self._z_frac_1d, self._z_frac_1d, out=self._z_frac_1d)
        np.multiply(self._z_frac_1d, np.float32(bend_x), out=self._cx_1d)
        np.multiply(self._z_frac_1d, np.float32(bend_y), out=self._cy_1d)

        np.add(self._base_angles[None, :], self._ring_twist[:, None], out=self._angles_2d)
        np.multiply(self._ring_deform, np.float32(0.85), out=self._radii_2d)
        self._radii_2d += np.float32(aperture)
        np.cos(self._angles_2d, out=self._cos_2d)
        np.sin(self._angles_2d, out=self._sin_2d)

        np.multiply(self._radii_2d, self._cos_2d, out=self._verts_3d[:, :, 0])
        self._verts_3d[:, :, 0] += self._cx_1d[:, None]
        np.multiply(self._radii_2d, self._sin_2d, out=self._verts_3d[:, :, 1])
        self._verts_3d[:, :, 1] += self._cy_1d[:, None]
        self._verts_3d[:, :, 2] = self._ring_z[:, None]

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

        depth_r = depth_norm.reshape(self._num_rings, self._ring_verts)
        ordered = self.ordered_ring_indices()
        fg_highlight = 0.28 * treble_c

        # Pack all edges back-to-front into preallocated arrays, then batch draw_lines.
        ea = self._edge_a
        eb = self._edge_b
        efg = self._edge_fg
        rv = self._ring_verts
        n_struts = int(self._strut_v.shape[0])
        pos = 0

        for k in range(self._num_rings - 1, -1, -1):
            r0 = ordered[k]
            d0 = float(depth_r[r0, 0])
            ring_bright = (1.0 - 0.82 * d0) + fg_highlight * (1.0 - d0)
            fg_idx = lut.quantize_level(min(1.0, max(0.06, ring_bright)))
            base0 = r0 * rv

            if k > 0:
                base_near = ordered[k - 1] * rv
                end_s = pos + n_struts
                ea[pos:end_s] = base0 + self._strut_v
                eb[pos:end_s] = base_near + self._strut_v
                efg[pos:end_s] = fg_idx
                pos = end_s

            end_p = pos + rv
            ea[pos:end_p] = base0 + self._perim_v0
            eb[pos:end_p] = base0 + self._perim_v1
            efg[pos:end_p] = fg_idx
            pos = end_p

        va = ea[:pos]
        vb = eb[:pos]
        vfg = efg[:pos]
        vis_a = visible[va]
        vis_b = visible[vb]
        both_vis = vis_a & vis_b
        if np.any(both_vis):
            # Batch draw_lines in 3 depth buckets so tiny far rings don't use near max_span.
            n_total = pos
            b1 = min(n_total, (self._num_rings // 2) * (rv + n_struts))
            b2 = min(n_total, b1 + max(1, self._num_rings // 4) * (rv + n_struts))
            for s, e in ((0, b1), (b1, b2), (b2, n_total)):
                if s >= e:
                    continue
                m = both_vis[s:e]
                if np.any(m):
                    vas = va[s:e][m]
                    vbs = vb[s:e][m]
                    self._canvas.draw_lines(px[vas], py[vas], px[vbs], py[vbs], vfg[s:e][m])

        partial = vis_a ^ vis_b
        if np.any(partial):
            for idx_p in np.flatnonzero(partial):
                seg = project_clipped_segment(
                    flat_verts[int(va[idx_p])],
                    flat_verts[int(vb[idx_p])],
                    sub_w=sub_w,
                    sub_h=sub_h,
                    fov_scale=fov_scale,
                    near_z=self._z_near,
                )
                if seg is not None:
                    self._canvas.draw_line(*seg, int(vfg[idx_p]))

        self._canvas.blit_to(grid, row_offset=row_offset)
