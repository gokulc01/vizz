"""4D Ripple Mesh: multi-band audio-reactive ~30°-tilted rectangular wireframe grid."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT

_HUB_PROFILE: NDArray[np.float32] = np.array([1.0, 0.55, 0.15], dtype=np.float32)
_PULSE_WAVELET: tuple[float, ...] = (1.0, 0.85, 0.35, -0.55, -0.75, -0.35)
_PULSE_LEN = len(_PULSE_WAVELET)
_TILT_RAD = math.radians(60.0)
_RESTING_LEVEL = np.float32(0.12)
_MIN_BASS_SPAN = 0.06


class MeshGridView:
    """Non-spinning infinite-looking rectangular wireframe with multi-band audio mapping."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        n_rows: int = 32,
        n_cols: int = 52,
        n_rings: int = 24,
    ) -> None:
        self._n_rows = max(6, n_rows)
        self._n_cols = max(8, n_cols)
        self._n_rings = max(8, n_rings)
        self._canvas = BrailleCanvas(width, height)

        rows = self._n_rows
        cols = self._n_cols
        nr = self._n_rings
        num_verts = rows * cols

        # Oversized flat rectangular sheet in local (X, Y) plane tilted ~60° back.
        self._span_x = 9.2
        self._span_y = 8.2
        xs = np.linspace(-self._span_x, self._span_x, cols, dtype=np.float32)
        ys = np.linspace(self._span_y, -self._span_y, rows, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)
        self._flat_x: NDArray[np.float32] = grid_x.ravel().astype(np.float32)
        self._flat_y: NDArray[np.float32] = grid_y.ravel().astype(np.float32)

        self._verts_3d: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)
        self._verts_3d[:, 0] = self._flat_x
        self._verts_3d[:, 1] = self._flat_y

        # Tilt ~60° backward around X-axis (deep floor perspective).
        self._cos_t = np.float32(math.cos(_TILT_RAD))
        self._sin_t = np.float32(math.sin(_TILT_RAD))
        self._base_cam: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)
        self._base_cam[:, 0] = self._flat_x
        self._base_cam[:, 1] = self._flat_y * self._cos_t
        self._base_cam[:, 2] = np.float32(8.2) + self._flat_y * self._sin_t
        self._cam_pts: NDArray[np.float32] = np.zeros((num_verts, 3), dtype=np.float32)

        # Static centered radial interpolation indices + dynamic off-center stereo pan buffers.
        self._r_max = float(math.hypot(self._span_x, self._span_y))
        self._r_scale = np.float32(nr / self._r_max)
        r_dist = np.sqrt(self._flat_x * self._flat_x + self._flat_y * self._flat_y)
        r_scaled = np.clip(r_dist * self._r_scale, 0.0, nr - 1e-5)
        self._r_idx0_center: NDArray[np.int32] = np.floor(r_scaled).astype(np.int32)
        self._r_idx1_center: NDArray[np.int32] = np.minimum(nr, self._r_idx0_center + 1).astype(
            np.int32
        )
        self._r_frac_center: NDArray[np.float32] = (r_scaled - self._r_idx0_center).astype(
            np.float32
        )

        self._r_idx0: NDArray[np.int32] = self._r_idx0_center.copy()
        self._r_idx1: NDArray[np.int32] = self._r_idx1_center.copy()
        self._r_frac: NDArray[np.float32] = self._r_frac_center.copy()

        # Instant t=0 core flash spatial envelope (peaking at center, smooth falloff r < 1.8).
        self._core_weight: NDArray[np.float32] = np.exp(-(r_dist * r_dist) / 2.2).astype(np.float32)

        # Angular sector basis for mid/vocal FFT sculpting.
        theta = np.arctan2(self._flat_y, self._flat_x)
        self._sector_bin: NDArray[np.int32] = (
            np.floor(((theta + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int32) & 7
        )
        self._cos2t: NDArray[np.float32] = np.cos(2.0 * theta).astype(np.float32)
        self._sin3t: NDArray[np.float32] = np.sin(3.0 * theta).astype(np.float32)
        self._sector_weights: NDArray[np.float32] = np.zeros(8, dtype=np.float32)
        self._vert_sector: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)

        # Deterministic sparse high-frequency glint patterns for treble/snare transients.
        row_idx = np.repeat(np.arange(rows, dtype=np.int32), cols)
        col_idx = np.tile(np.arange(cols, dtype=np.int32), rows)
        self._glint_a: NDArray[np.float32] = np.where(
            ((row_idx * 7 + col_idx * 11) % 17) == 0, 1.0, 0.0
        ).astype(np.float32)
        self._glint_b: NDArray[np.float32] = np.where(
            ((row_idx * 5 + col_idx * 13 + 4) % 17) == 0, 1.0, 0.0
        ).astype(np.float32)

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

        # 1D cylindrical radial wave PDE buffers (rings 0..nr).
        self._u_prev: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._u_curr: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._u_next: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._lap: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)
        self._vel: NDArray[np.float32] = np.zeros(nr + 1, dtype=np.float32)

        # Preallocated per-vertex and per-edge scratch buffers (zero steady-state allocs).
        self._vert_h: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._vert_h1: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._n_disp: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._px: NDArray[np.int32] = np.zeros(num_verts, dtype=np.int32)
        self._py: NDArray[np.int32] = np.zeros(num_verts, dtype=np.int32)
        self._depth_norm: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._visible: NDArray[np.bool_] = np.zeros(num_verts, dtype=np.bool_)
        self._proj_tmp: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
        self._tmp_f32_b: NDArray[np.float32] = np.zeros(num_verts, dtype=np.float32)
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

        r_idx = np.arange(1, nr, dtype=np.float32)
        self._inv_2r: NDArray[np.float32] = (np.float32(0.225) / r_idx).astype(np.float32)

        self._sponge: NDArray[np.float32] = np.ones(nr + 1, dtype=np.float32)
        sponge_vals = (0.94, 0.86, 0.72)
        for k, val in enumerate(sponge_vals):
            idx = nr - len(sponge_vals) + k
            if 1 <= idx < nr:
                self._sponge[idx] = np.float32(val)

        self._bass_peak: float = _MIN_BASS_SPAN
        self._bass_floor: float = 0.0
        self._bass_agc_prev: float = 0.0
        self._treble_prev: float = 0.0
        self._mid_smooth: float = 0.0
        self._mid_phase: float = 0.0
        self._core_flash: float = 0.0
        self._treble_flash: float = 0.0
        self._glint_toggle: int = 0
        self._pan_smooth: float = 0.0
        self._push_activity: float = 0.0
        self._beat_cooldown_s: float = 0.0
        self._pulse_frames: int = 0
        self._pulse_amp: float = 0.0

    @property
    def edge_count(self) -> int:
        """Total number of precomputed rectangular wireframe edges."""
        return int(self._edge_a.shape[0])

    def reset(self) -> None:
        """Reset wave height-field and onset buffers to a calm resting grid."""
        self._u_prev.fill(0.0)
        self._u_curr.fill(0.0)
        self._u_next.fill(0.0)
        self._vert_h.fill(0.0)
        self._vert_h1.fill(0.0)
        self._n_disp.fill(0.0)
        self._sector_weights.fill(0.0)
        self._verts_3d[:, 2] = np.float32(0.0)
        self._bass_peak = _MIN_BASS_SPAN
        self._bass_floor = 0.0
        self._bass_agc_prev = 0.0
        self._treble_prev = 0.0
        self._mid_smooth = 0.0
        self._mid_phase = 0.0
        self._core_flash = 0.0
        self._treble_flash = 0.0
        self._glint_toggle = 0
        self._pan_smooth = 0.0
        self._push_activity = 0.0
        self._beat_cooldown_s = 0.0
        self._pulse_frames = 0
        self._pulse_amp = 0.0

    def _step_radial_pde(
        self, *, dt: float, c2: float = 0.20, base_damp: float | None = None
    ) -> None:
        """Advance cylindrical 1D radial wave PDE by one CFL-stable step."""
        dt_norm = min(1.5, max(0.15, dt * 60.0))
        damp_rate = (
            0.992 - (0.992 - 0.935) * self._push_activity if base_damp is None else base_damp
        )
        damp = np.float32(damp_rate**dt_norm)
        c2_eff = min(0.24, c2 * dt_norm)
        c2_f = np.float32(c2_eff)
        c_dt = np.float32(min(0.9, math.sqrt(c2_eff)))

        curr = self._u_curr
        prev = self._u_prev
        nxt = self._u_next

        lap0 = np.float32(2.0) * (curr[1] - curr[0])
        vel0 = (curr[0] - prev[0]) * damp
        nxt[0] = curr[0] + vel0 + c2_f * lap0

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

        nxt[-1] = (curr[-1] - c_dt * (curr[-1] - curr[-2])) * np.float32(0.94)
        if self._pulse_frames == 0 and self._push_activity > 0.05:
            nxt[0] *= np.float32(max(0.85, 1.0 - 0.06 * self._push_activity * dt_norm))
            nxt[1] *= np.float32(max(0.90, 1.0 - 0.03 * self._push_activity * dt_norm))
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
        bins: NDArray[object] | None = None,
        samples: NDArray[object] | None = None,
    ) -> None:
        """Step multi-band audio-reactive ripple physics and render tilted grid."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        bass_c = min(1.0, max(0.0, float(bass)))
        mid_c = min(1.0, max(0.0, float(mid)))
        treble_c = min(1.0, max(0.0, float(treble)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))
        dt_c = min(0.25, max(0.0, float(dt)))

        if animate:
            if self._beat_cooldown_s > 0.0:
                self._beat_cooldown_s = max(0.0, self._beat_cooldown_s - dt_c)

            # 1. Dynamic sim_dt-normalized bass AGC onset detector.
            a_peak = 1.0 - math.exp(-dt_c / (0.030 if bass_c > self._bass_peak else 2.5))
            self._bass_peak += a_peak * (bass_c - self._bass_peak)

            a_floor = 1.0 - math.exp(-dt_c / (0.050 if bass_c < self._bass_floor else 1.5))
            self._bass_floor += a_floor * (bass_c - self._bass_floor)

            span = max(self._bass_peak - self._bass_floor, _MIN_BASS_SPAN)
            bass_agc = min(1.0, max(0.0, (bass_c - self._bass_floor) / span))
            bass_flux = max(0.0, bass_agc - self._bass_agc_prev)
            self._bass_agc_prev = bass_agc

            onset = (bass_flux > 0.22 and bass_agc > 0.30) or (
                beat_triggered and bass_c > _MIN_BASS_SPAN * 0.5
            )
            if onset and self._beat_cooldown_s <= 0.0:
                self._pulse_frames = _PULSE_LEN
                strength = max(bass_agc, beat_c)
                self._pulse_amp = 0.55 + 0.75 * strength
                self._core_flash = min(1.0, 0.55 + 0.45 * strength)
                self._beat_cooldown_s = 0.11
            else:
                self._core_flash *= math.exp(-dt_c * 24.0)
                if self._core_flash < 1e-3:
                    self._core_flash = 0.0

            if self._pulse_frames > 0:
                step_idx = _PULSE_LEN - self._pulse_frames
                hub_delta = 0.24 * self._pulse_amp * _PULSE_WAVELET[step_idx]
                self._pulse_frames -= 1
                self._push_activity = 1.0
                self._u_curr[:3] += _HUB_PROFILE * np.float32(hub_delta)
                np.clip(self._u_curr[:3], np.float32(-1.6), np.float32(1.6), out=self._u_curr[:3])
            else:
                self._push_activity *= math.exp(-dt_c * 14.0)
                if self._push_activity < 1e-3:
                    self._push_activity = 0.0

            # 2. Melody / Vocals (mid FFT bins or mid envelope) -> angular sector weights.
            mid_rate = 18.0 if mid_c > self._mid_smooth else 6.0
            self._mid_smooth += min(1.0, dt_c * mid_rate) * (mid_c - self._mid_smooth)
            self._mid_phase += dt_c * (1.2 + 2.8 * self._mid_smooth)

            if bins is not None and len(bins) >= 16:
                n_bins = len(bins)
                lo = n_bins // 8
                hi = max(lo + 8, n_bins // 2)
                step = max(1, (hi - lo) // 8)
                for s_idx in range(8):
                    b_val = float(bins[min(n_bins - 1, lo + s_idx * step)])
                    b_val = min(1.0, max(0.0, b_val))
                    s_rate = 18.0 if b_val > self._sector_weights[s_idx] else 6.0
                    self._sector_weights[s_idx] += min(1.0, dt_c * s_rate) * (
                        b_val - self._sector_weights[s_idx]
                    )

            # 3. Snares / Hi-Hats (treble transients) -> fast localized spike + glint flash.
            treble_attack = max(0.0, treble_c - self._treble_prev)
            self._treble_prev = treble_c
            if treble_attack > 0.12 or (treble_c > 0.78 and self._treble_flash < 0.2):
                self._treble_flash = min(
                    1.0, max(self._treble_flash, 0.55 + 1.8 * max(treble_attack, 0.15))
                )
                self._glint_toggle ^= 1
            else:
                self._treble_flash *= math.exp(-dt_c * 22.0)
                if self._treble_flash < 1e-3:
                    self._treble_flash = 0.0

            # 4. Stereo L/R pan -> off-center drop point within inner ~28% radius.
            if samples is not None and getattr(samples, "ndim", 0) == 2 and samples.shape[1] >= 2:
                s_arr = np.asarray(samples, dtype=np.float32)
                rms_l = float(np.sqrt(np.mean(s_arr[:, 0] * s_arr[:, 0])))
                rms_r = float(np.sqrt(np.mean(s_arr[:, 1] * s_arr[:, 1])))
                pan = max(-1.0, min(1.0, (rms_r - rms_l) / (rms_r + rms_l + 1e-6)))
                self._pan_smooth += min(1.0, dt_c * 10.0) * (pan - self._pan_smooth)
            else:
                self._pan_smooth *= math.exp(-dt_c * 8.0)
                if abs(self._pan_smooth) < 1e-3:
                    self._pan_smooth = 0.0

            substeps = max(1, min(4, math.ceil(dt_c / 0.022)))
            sub_dt = dt_c / substeps
            for _ in range(substeps):
                self._step_radial_pde(dt=sub_dt)

        # Compute radial sampling coordinates (fast-path centered when pan is near zero).
        if abs(self._pan_smooth) < 0.02:
            r_idx0 = self._r_idx0_center
            r_idx1 = self._r_idx1_center
            r_frac = self._r_frac_center
        else:
            ox = np.float32(self._pan_smooth * 2.2)
            np.subtract(self._flat_x, ox, out=self._proj_tmp)
            np.multiply(self._proj_tmp, self._proj_tmp, out=self._proj_tmp)
            np.multiply(self._flat_y, self._flat_y, out=self._tmp_f32_b)
            self._proj_tmp += self._tmp_f32_b
            np.sqrt(self._proj_tmp, out=self._proj_tmp)
            self._proj_tmp *= self._r_scale
            np.clip(
                self._proj_tmp,
                np.float32(0.0),
                np.float32(self._n_rings - 1e-5),
                out=self._proj_tmp,
            )
            np.floor(self._proj_tmp, out=self._tmp_f32_b)
            np.copyto(self._r_idx0, self._tmp_f32_b, casting="unsafe")
            np.add(self._r_idx0, 1, out=self._r_idx1)
            np.minimum(self._r_idx1, self._n_rings, out=self._r_idx1)
            np.subtract(self._proj_tmp, self._tmp_f32_b, out=self._r_frac)
            r_idx0, r_idx1, r_frac = self._r_idx0, self._r_idx1, self._r_frac

        # Interpolate circular wave height onto every (row, col) vertex in-place.
        np.take(self._u_curr, r_idx0, out=self._vert_h)
        np.take(self._u_curr, r_idx1, out=self._vert_h1)
        self._vert_h1 -= self._vert_h
        self._vert_h1 *= r_frac
        self._vert_h += self._vert_h1

        # Apply angular sector sculpting from mid FFT bins or mid envelope.
        if bins is not None and len(bins) >= 16:
            np.take(self._sector_weights, self._sector_bin, out=self._vert_sector)
            self._vert_sector -= np.float32(np.mean(self._sector_weights))
            self._vert_sector *= np.float32(0.65)
            self._vert_sector += np.float32(1.0)
            self._vert_h *= self._vert_sector
        elif self._mid_smooth > 0.02:
            c2_w = np.float32(0.28 * self._mid_smooth * math.cos(self._mid_phase))
            s3_w = np.float32(0.22 * self._mid_smooth * math.sin(self._mid_phase * 0.7))
            np.multiply(self._cos2t, c2_w, out=self._vert_sector)
            np.multiply(self._sin3t, s3_w, out=self._tmp_f32_b)
            self._vert_sector += self._tmp_f32_b
            self._vert_sector += np.float32(1.0)
            self._vert_h *= self._vert_sector

        # Add instant t=0 core flash elevation and localized treble transient jabs.
        if self._core_flash > 0.01:
            np.multiply(self._core_weight, np.float32(0.55 * self._core_flash), out=self._proj_tmp)
            self._vert_h += self._proj_tmp
        active_glint = self._glint_a if self._glint_toggle == 0 else self._glint_b
        if self._treble_flash > 0.01:
            np.multiply(active_glint, np.float32(0.32 * self._treble_flash), out=self._proj_tmp)
            self._vert_h += self._proj_tmp

        np.clip(self._vert_h, np.float32(-1.6), np.float32(1.6), out=self._vert_h)
        np.multiply(self._vert_h, np.float32(1.35), out=self._n_disp)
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

        # In-place perspective projection into preallocated buffers (zero allocs).
        z = self._cam_pts[:, 2]
        np.greater(z, np.float32(0.5), out=self._visible)
        np.maximum(np.float32(0.5), z, out=self._proj_tmp)
        np.divide(np.float32(fov_scale), self._proj_tmp, out=self._inv_z)

        np.multiply(self._cam_pts[:, 0], self._inv_z, out=self._proj_tmp)
        self._proj_tmp += np.float32(sub_w * 0.5)
        np.rint(self._proj_tmp, out=self._proj_tmp)
        np.copyto(self._px, self._proj_tmp, casting="unsafe")

        np.multiply(self._cam_pts[:, 1], -self._inv_z, out=self._proj_tmp)
        self._proj_tmp += np.float32(sub_h * 0.34)
        np.rint(self._proj_tmp, out=self._proj_tmp)
        np.copyto(self._py, self._proj_tmp, casting="unsafe")

        np.maximum(np.float32(0.5), z, out=self._depth_norm)
        self._depth_norm -= np.float32(0.5)
        self._depth_norm *= np.float32(1.0 / 16.0)
        np.clip(self._depth_norm, np.float32(0.0), np.float32(1.0), out=self._depth_norm)

        # Silence = still & dim (constant palette index) to minimize resting ANSI dirty churn;
        # active wave crests, t=0 core flash, and treble glints illuminate bright LUT indices.
        np.abs(self._vert_h, out=self._vert_abs)
        np.multiply(self._vert_abs, np.float32(0.72), out=self._vert_level)
        self._vert_level += np.float32(0.22)
        if self._core_flash > 0.01:
            np.multiply(self._core_weight, np.float32(0.65 * self._core_flash), out=self._proj_tmp)
            self._vert_level += self._proj_tmp
        if self._treble_flash > 0.01:
            np.multiply(active_glint, np.float32(0.65 * self._treble_flash), out=self._proj_tmp)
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
