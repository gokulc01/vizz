"""3D Line Ripple: spectrometer-line frequency ridges propagating across a tilted 3D grid."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT

_TILT_RAD = math.radians(60.0)
_RESTING_LEVEL = np.float32(0.12)


class LineRippleView:
    """Stationary ~30°-tilted wireframe driven by a center horizontal spectrometer line."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        n_rows: int = 44,
        n_cols: int = 68,
    ) -> None:
        self._n_rows = max(8, n_rows)
        self._n_cols = max(8, n_cols)
        self._src_row = self._n_rows // 2
        self._canvas = BrailleCanvas(width, height)

        rows = self._n_rows
        cols = self._n_cols
        num_verts = rows * cols

        # Oversized flat rectangular sheet in local (X, Y) plane tilted ~60° back (deep floor).
        self._span_x = 9.2
        self._span_y = 7.6
        xs = np.linspace(-self._span_x, self._span_x, cols, dtype=np.float32)
        ys = np.linspace(self._span_y, -self._span_y, rows, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)
        flat_x = grid_x.ravel().astype(np.float32)
        flat_y = grid_y.ravel().astype(np.float32)

        self._verts_3d: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)
        self._verts_3d[:, 0] = flat_x
        self._verts_3d[:, 1] = flat_y

        # Tilt ~60° backward around X-axis (closer to 90° horizontal floor plane).
        self._cos_t = np.float32(math.cos(_TILT_RAD))
        self._sin_t = np.float32(math.sin(_TILT_RAD))
        self._base_cam: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)
        self._base_cam[:, 0] = flat_x
        self._base_cam[:, 1] = flat_y * self._cos_t
        self._base_cam[:, 2] = np.float32(8.6) + flat_y * self._sin_t
        self._cam_pts: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)

        # Static rectangular wireframe edges: horizontal row lines + vertical column lines.
        edge_a_list: list[int] = []
        edge_b_list: list[int] = []
        for r in range(rows):
            base = r * cols
            for c in range(cols - 1):
                edge_a_list.append(base + c)
                edge_b_list.append(base + c + 1)
        for r in range(rows - 1):
            base = r * cols
            next_base = (r + 1) * cols
            for c in range(cols):
                edge_a_list.append(base + c)
                edge_b_list.append(next_base + c)

        self._edge_a: NDArray[np.int32] = np.array(edge_a_list, dtype=np.int32)
        self._edge_b: NDArray[np.int32] = np.array(edge_b_list, dtype=np.int32)
        num_edges = len(edge_a_list)

        # 2D wave PDE height-field buffers (n_rows, n_cols) for zero-copy Z propagation.
        self._u_prev: NDArray[np.float32] = np.zeros((rows, cols), dtype=np.float32)
        self._u_curr: NDArray[np.float32] = np.zeros((rows, cols), dtype=np.float32)
        self._u_next: NDArray[np.float32] = np.zeros((rows, cols), dtype=np.float32)
        self._lap_z: NDArray[np.float32] = np.zeros((rows, cols), dtype=np.float32)
        self._lap_x: NDArray[np.float32] = np.zeros((rows, cols), dtype=np.float32)
        self._vel: NDArray[np.float32] = np.zeros((rows, cols), dtype=np.float32)

        # Absorbing sponge on outer off-screen rows (0..2 and rows-3..rows-1).
        self._row_sponge: NDArray[np.float32] = np.ones((rows, 1), dtype=np.float32)
        for k, val in enumerate((0.68, 0.82, 0.92)):
            if k < rows // 2:
                self._row_sponge[k, 0] = np.float32(val)
                self._row_sponge[rows - 1 - k, 0] = np.float32(val)

        # Spectrometer line FFT bin mapping & onset shaper buffers.
        self._bin_sample_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._line_raw: NDArray[np.float32] = np.zeros(cols, dtype=np.float32)
        self._line_prev: NDArray[np.float32] = np.zeros(cols, dtype=np.float32)
        self._line_flux: NDArray[np.float32] = np.zeros(cols, dtype=np.float32)
        self._line_drive: NDArray[np.float32] = np.zeros(cols, dtype=np.float32)
        self._src_mask: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        src_start = self._src_row * cols
        self._src_mask[src_start : src_start + cols] = np.float32(1.0)

        # Preallocated per-vertex and per-edge scratch buffers (zero steady-state allocs).
        self._n_disp: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._px: NDArray[np.int32] = np.zeros(num_verts, dtype=np.int32)
        self._py: NDArray[np.int32] = np.zeros(num_verts, dtype=np.int32)
        self._depth_norm: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._visible: NDArray[np.bool_] = np.zeros(num_verts, dtype=np.bool_)
        self._proj_tmp: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._inv_z: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._vert_abs: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._vert_level: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._resting_mask: NDArray[np.bool_] = np.zeros(num_verts, dtype=np.bool_)

        self._edge_vis: NDArray[np.bool_] = np.zeros(num_edges, dtype=np.bool_)
        self._vis_tmp: NDArray[np.bool_] = np.zeros(num_edges, dtype=np.bool_)
        self._bucket_mask: NDArray[np.bool_] = np.zeros(num_edges, dtype=np.bool_)
        self._x0: NDArray[np.int32] = np.zeros(num_edges, dtype=np.int32)
        self._y0: NDArray[np.int32] = np.zeros(num_edges, dtype=np.int32)
        self._x1: NDArray[np.int32] = np.zeros(num_edges, dtype=np.int32)
        self._y1: NDArray[np.int32] = np.zeros(num_edges, dtype=np.int32)
        self._spans: NDArray[np.int32] = np.zeros(num_edges, dtype=np.int32)
        self._span_tmp: NDArray[np.int32] = np.zeros(num_edges, dtype=np.int32)
        self._edge_level: NDArray[np.float32] = np.zeros(num_edges, dtype=np.float32)
        self._edge_tmp: NDArray[np.float32] = np.zeros(num_edges, dtype=np.float32)
        self._fg_all: NDArray[np.int16] = np.zeros(num_edges, dtype=np.int16)

        self._src_flash: float = 0.0

    @property
    def edge_count(self) -> int:
        """Total number of precomputed rectangular wireframe edges."""
        return int(self._edge_a.shape[0])

    def reset(self) -> None:
        """Reset 2D wave buffers and spectrometer line state to rest."""
        self._u_prev.fill(0.0)
        self._u_curr.fill(0.0)
        self._u_next.fill(0.0)
        self._line_raw.fill(0.0)
        self._line_prev.fill(0.0)
        self._line_flux.fill(0.0)
        self._line_drive.fill(0.0)
        self._n_disp.fill(0.0)
        self._verts_3d[:, 2] = np.float32(0.0)
        self._src_flash = 0.0

    def _step_wave_pde(self, *, dt: float, c2_z: float = 0.14, c2_x: float = 0.03) -> None:
        """Advance 2D anisotropic wave PDE (strong Z travel, mild X coupling)."""
        dt_norm = min(1.5, max(0.15, dt * 60.0))
        damp = np.float32(0.968**dt_norm)
        cz_eff = min(0.22, c2_z * dt_norm)
        cx_eff = min(0.05, c2_x * dt_norm)
        cz_f = np.float32(cz_eff)
        cx_f = np.float32(cx_eff)
        c_dt = np.float32(min(0.9, math.sqrt(cz_eff)))

        curr = self._u_curr
        prev = self._u_prev
        nxt = self._u_next

        # Interior rows (1..rows-2) and cols (1..cols-2)
        c_in = curr[1:-1, 1:-1]
        p_in = prev[1:-1, 1:-1]
        lz = self._lap_z[1:-1, 1:-1]
        lx = self._lap_x[1:-1, 1:-1]
        v_in = self._vel[1:-1, 1:-1]

        np.add(curr[2:, 1:-1], curr[:-2, 1:-1], out=lz)
        np.multiply(c_in, np.float32(2.0), out=v_in)
        lz -= v_in
        lz *= cz_f

        np.add(curr[1:-1, 2:], curr[1:-1, :-2], out=lx)
        lx -= v_in
        lx *= cx_f

        np.subtract(c_in, p_in, out=v_in)
        v_in *= damp
        np.add(c_in, v_in, out=nxt[1:-1, 1:-1])
        nxt[1:-1, 1:-1] += lz
        nxt[1:-1, 1:-1] += lx

        # Neumann edges on left/right columns
        nxt[1:-1, 0] = nxt[1:-1, 1]
        nxt[1:-1, -1] = nxt[1:-1, -2]

        # 1st-order Sommerfeld open radiation boundary on top/bottom far edges
        nxt[0, :] = (curr[0, :] - c_dt * (curr[0, :] - curr[1, :])) * np.float32(0.92)
        nxt[-1, :] = (curr[-1, :] - c_dt * (curr[-1, :] - curr[-2, :])) * np.float32(0.92)

        nxt *= self._row_sponge
        np.clip(nxt, np.float32(-1.6), np.float32(1.6), out=nxt)
        self._u_prev, self._u_curr, self._u_next = self._u_curr, self._u_next, self._u_prev

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object] | None = None,
        *,
        bass: float = 0.0,
        treble: float = 0.0,
        beat_triggered: bool = False,
        beat_intensity: float = 0.0,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Inject FFT spectrometer line at center row and propagate ridges across Z."""
        _ = (bass, treble)
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        dt_c = min(0.25, max(0.0, float(dt)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))

        if animate:
            if bins is not None and len(bins) > 0:
                n_bins = len(bins)
                if self._bin_sample_idx.shape[0] != self._n_cols or (
                    n_bins > 1 and self._bin_sample_idx[-1] >= n_bins
                ):
                    self._bin_sample_idx = np.linspace(
                        0, max(0, n_bins - 1), self._n_cols, dtype=np.intp
                    )
                np.take(
                    np.asarray(bins, dtype=np.float32), self._bin_sample_idx, out=self._line_raw
                )
                np.clip(self._line_raw, np.float32(0.0), np.float32(1.0), out=self._line_raw)
                # Noise gate so silent frequency bins stay completely flat
                self._line_raw[self._line_raw < np.float32(0.04)] = np.float32(0.0)
            else:
                self._line_raw.fill(0.0)

            np.subtract(self._line_raw, self._line_prev, out=self._line_flux)
            np.maximum(self._line_flux, np.float32(0.0), out=self._line_flux)
            np.copyto(self._line_prev, self._line_raw)

            # Fast attack drive along center spectrometer line
            np.multiply(self._line_raw, np.float32(0.85), out=self._line_drive)
            self._line_drive += self._line_flux * np.float32(0.65)
            np.clip(self._line_drive, np.float32(0.0), np.float32(1.4), out=self._line_drive)

            src_row = self._u_curr[self._src_row]
            active_bins = self._line_drive > np.float32(0.01)
            if np.any(active_bins):
                src_row[active_bins] += np.float32(0.55) * (
                    self._line_drive[active_bins] - src_row[active_bins]
                )

            if beat_triggered:
                self._src_flash = min(1.0, 0.65 + 0.35 * beat_c)
            else:
                self._src_flash *= math.exp(-dt_c * 20.0)
                if self._src_flash < 1e-3:
                    self._src_flash = 0.0

            substeps = max(1, min(4, math.ceil(dt_c / 0.022)))
            sub_dt = dt_c / substeps
            for _ in range(substeps):
                self._step_wave_pde(dt=sub_dt)

        vert_h = self._u_curr.ravel()
        np.multiply(vert_h, np.float32(1.35), out=self._n_disp)
        self._verts_3d[:, 2] = self._n_disp

        # Displace along tilted sheet normal (0, sin(30°), -cos(30°)) over stationary base.
        np.copyto(self._cam_pts[:, 0], self._base_cam[:, 0])
        np.multiply(self._n_disp, self._sin_t, out=self._cam_pts[:, 1])
        self._cam_pts[:, 1] += self._base_cam[:, 1]
        np.multiply(self._n_disp, -self._cos_t, out=self._cam_pts[:, 2])
        self._cam_pts[:, 2] += self._base_cam[:, 2]

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        fov_scale = min(sub_w, sub_h * 1.15) * 1.18

        z = self._cam_pts[:, 2]
        np.greater(z, np.float32(0.5), out=self._visible)
        np.maximum(np.float32(0.5), z, out=self._proj_tmp)
        np.divide(np.float32(fov_scale), self._proj_tmp, out=self._inv_z)

        np.multiply(self._cam_pts[:, 0], self._inv_z, out=self._proj_tmp)
        self._proj_tmp += np.float32(sub_w * 0.5)
        np.rint(self._proj_tmp, out=self._proj_tmp)
        np.copyto(self._px, self._proj_tmp, casting="unsafe")

        np.multiply(self._cam_pts[:, 1], -self._inv_z, out=self._proj_tmp)
        self._proj_tmp += np.float32(sub_h * 0.42)
        np.rint(self._proj_tmp, out=self._proj_tmp)
        np.copyto(self._py, self._proj_tmp, casting="unsafe")

        np.maximum(np.float32(0.5), z, out=self._depth_norm)
        self._depth_norm -= np.float32(0.5)
        self._depth_norm *= np.float32(1.0 / 16.0)
        np.clip(self._depth_norm, np.float32(0.0), np.float32(1.0), out=self._depth_norm)

        # Silence = still & dim (_RESTING_LEVEL); active ridges & center source line glow bright.
        np.abs(vert_h, out=self._vert_abs)
        np.multiply(self._vert_abs, np.float32(0.75), out=self._vert_level)
        self._vert_level += np.float32(0.22)
        if self._src_flash > 0.01:
            np.multiply(self._src_mask, np.float32(0.40 * self._src_flash), out=self._proj_tmp)
            self._vert_level += self._proj_tmp
        np.multiply(self._depth_norm, np.float32(0.14), out=self._proj_tmp)
        self._vert_level -= self._proj_tmp

        np.less_equal(self._vert_abs, np.float32(0.035), out=self._resting_mask)
        self._vert_level[self._resting_mask] = _RESTING_LEVEL
        np.clip(self._vert_level, _RESTING_LEVEL, np.float32(1.0), out=self._vert_level)

        ea = self._edge_a
        eb = self._edge_b
        np.take(self._px, ea, out=self._x0)
        np.take(self._py, ea, out=self._y0)
        np.take(self._px, eb, out=self._x1)
        np.take(self._py, eb, out=self._y1)

        np.take(self._visible, ea, out=self._edge_vis)
        np.take(self._visible, eb, out=self._vis_tmp)
        self._edge_vis &= self._vis_tmp

        x0, y0, x1, y1 = self._x0, self._y0, self._x1, self._y1
        self._edge_vis &= ~(
            ((x0 < 0) & (x1 < 0))
            | ((x0 >= sub_w) & (x1 >= sub_w))
            | ((y0 < 0) & (y1 < 0))
            | ((y0 >= sub_h) & (y1 >= sub_h))
        )

        if np.any(self._edge_vis):
            np.take(self._vert_level, ea, out=self._edge_level)
            np.take(self._vert_level, eb, out=self._edge_tmp)
            np.maximum(self._edge_level, self._edge_tmp, out=self._edge_level)
            self._edge_level *= np.float32(PALETTE_SIZE - 1)
            np.rint(self._edge_level, out=self._edge_level)
            np.clip(
                self._edge_level,
                np.float32(0.0),
                np.float32(PALETTE_SIZE - 1),
                out=self._edge_level,
            )
            np.copyto(self._fg_all, self._edge_level, casting="unsafe")

            np.subtract(x1, x0, out=self._spans)
            np.abs(self._spans, out=self._spans)
            np.subtract(y1, y0, out=self._span_tmp)
            np.abs(self._span_tmp, out=self._span_tmp)
            np.maximum(self._spans, self._span_tmp, out=self._spans)

            fg_all = self._fg_all
            e_vis = self._edge_vis
            spans = self._spans
            bmask = self._bucket_mask

            _ = lut
            np.less_equal(spans, 5, out=bmask)
            bmask &= e_vis
            if np.any(bmask):
                self._canvas.draw_lines(x0[bmask], y0[bmask], x1[bmask], y1[bmask], fg_all[bmask])

            np.greater(spans, 5, out=bmask)
            np.less_equal(spans, 14, out=self._vis_tmp)
            bmask &= self._vis_tmp
            bmask &= e_vis
            if np.any(bmask):
                self._canvas.draw_lines(x0[bmask], y0[bmask], x1[bmask], y1[bmask], fg_all[bmask])

            np.greater(spans, 14, out=bmask)
            np.less_equal(spans, 40, out=self._vis_tmp)
            bmask &= self._vis_tmp
            bmask &= e_vis
            if np.any(bmask):
                self._canvas.draw_lines(x0[bmask], y0[bmask], x1[bmask], y1[bmask], fg_all[bmask])

            np.greater(spans, 40, out=bmask)
            bmask &= e_vis
            if np.any(bmask):
                self._canvas.draw_lines(x0[bmask], y0[bmask], x1[bmask], y1[bmask], fg_all[bmask])

        self._canvas.blit_to(grid, row_offset=row_offset)
