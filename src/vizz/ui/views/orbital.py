"""Orbital Harmonics (12-Note Gravity Well) visualization mode on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import _BRAILLE_BITS, BrailleCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT

_BIT_LUT = np.array(_BRAILLE_BITS, dtype=np.uint8)
NUM_BODIES = 12


class OrbitalHarmonicsView:
    """12-body audio-reactive solar system mapped to pitch classes C through B."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        trail_len: int = 56,
    ) -> None:
        self._trail_len = max(8, trail_len)
        self._canvas = BrailleCanvas(width, height)

        self._g_base = 1.4
        self._eps2 = np.float32(0.08 * 0.08)
        self._r_min = np.float32(0.16)

        # Nested orbital radii from 0.24 to 0.90
        self._r_home: NDArray[np.float32] = np.linspace(0.24, 0.90, NUM_BODIES, dtype=np.float32)
        self._pos: NDArray[np.float32] = np.zeros((NUM_BODIES, 2), dtype=np.float32)
        self._vel: NDArray[np.float32] = np.zeros((NUM_BODIES, 2), dtype=np.float32)
        self._acc: NDArray[np.float32] = np.zeros((NUM_BODIES, 2), dtype=np.float32)
        self._new_acc: NDArray[np.float32] = np.zeros((NUM_BODIES, 2), dtype=np.float32)
        self._trail: NDArray[np.float32] = np.zeros(
            (NUM_BODIES, self._trail_len, 2),
            dtype=np.float32,
        )
        self._intensities: NDArray[np.float32] = np.full(NUM_BODIES, 0.2, dtype=np.float32)

        # Preallocated scratch buffers for zero-allocation physics & scatter
        self._r2: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._r_mag: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._denom: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._inv_r3: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._r_hat: NDArray[np.float32] = np.zeros((NUM_BODIES, 2), dtype=np.float32)
        self._v_rad: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._v_tan: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._v_orb: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._spring: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._tan_force: NDArray[np.float32] = np.zeros(NUM_BODIES, dtype=np.float32)
        self._trail_sx: NDArray[np.intp] = np.zeros((NUM_BODIES, self._trail_len), dtype=np.intp)
        self._trail_sy: NDArray[np.intp] = np.zeros((NUM_BODIES, self._trail_len), dtype=np.intp)

        self._head = 0
        self._count = 0
        self._shock_r = 0.0
        self._shock_alpha = 0.0
        self._star_phase = 0.0

        self.reset()

    @property
    def positions(self) -> NDArray[np.float32]:
        """Expose current (12, 2) body positions for testing."""
        return self._pos

    @property
    def planet_intensities(self) -> NDArray[np.float32]:
        """Expose current (12,) body brightness intensities for testing."""
        return self._intensities

    @property
    def trail_count(self) -> int:
        """Number of valid trail points stored per body."""
        return self._count

    @property
    def trail_head(self) -> int:
        """Next write slot in circular trail buffer."""
        return self._head

    def reset(self) -> None:
        """Initialize 12 circular orbits and warm up 40 silent Velocity Verlet steps."""
        angles = np.arange(NUM_BODIES, dtype=np.float32) * np.float32(2.399963)
        self._pos[:, 0] = self._r_home * np.cos(angles)
        self._pos[:, 1] = self._r_home * np.sin(angles)

        speeds = np.sqrt(self._g_base / np.maximum(0.1, self._r_home)).astype(np.float32)
        self._vel[:, 0] = -speeds * np.sin(angles)
        self._vel[:, 1] = speeds * np.cos(angles)

        self._compute_accel(self._pos, self._vel, self._g_base, out=self._acc)
        self._trail.fill(0.0)
        self._head = 0
        self._count = 0
        self._shock_r = 0.0
        self._shock_alpha = 0.0

        for _ in range(40):
            self._verlet_step(self._g_base, 1.0 / 60.0)
            self._append_trail()

    def _compute_accel(
        self,
        pos: NDArray[np.float32],
        vel: NDArray[np.float32],
        g_eff: float,
        *,
        out: NDArray[np.float32],
    ) -> None:
        """Compute central gravity, radial spring/damping, and Keplerian speed regulation."""
        np.multiply(pos[:, 0], pos[:, 0], out=self._r2)
        self._r2 += pos[:, 1] * pos[:, 1]
        np.maximum(self._r2, np.float32(1e-6), out=self._r_mag)
        np.sqrt(self._r_mag, out=self._r_mag)

        np.divide(pos[:, 0], self._r_mag, out=self._r_hat[:, 0])
        np.divide(pos[:, 1], self._r_mag, out=self._r_hat[:, 1])

        np.add(self._r2, self._eps2, out=self._denom)
        np.power(self._denom, np.float32(1.5), out=self._denom)
        np.maximum(self._denom, np.float32(1e-5), out=self._denom)
        np.divide(np.float32(-g_eff), self._denom, out=self._inv_r3)

        np.multiply(pos[:, 0], self._inv_r3, out=out[:, 0])
        np.multiply(pos[:, 1], self._inv_r3, out=out[:, 1])

        # Decompose velocity into radial (v_rad) and prograde tangential (v_tan) components
        np.multiply(self._r_hat[:, 0], vel[:, 0], out=self._v_rad)
        self._v_rad += self._r_hat[:, 1] * vel[:, 1]

        np.multiply(self._r_hat[:, 0], vel[:, 1], out=self._v_tan)
        self._v_tan -= self._r_hat[:, 1] * vel[:, 0]

        # Radial restoring spring + radial-only damping + smooth inner exclusion barrier
        np.subtract(self._r_mag, self._r_home, out=self._spring)
        self._spring *= np.float32(-4.5)
        self._spring -= np.float32(1.2) * self._v_rad

        barrier_edge = np.float32(self._r_min + 0.04)
        np.subtract(barrier_edge, self._r_mag, out=self._denom)
        np.maximum(self._denom, np.float32(0.0), out=self._denom)
        self._spring += self._denom * np.float32(40.0)

        out[:, 0] += self._r_hat[:, 0] * self._spring
        out[:, 1] += self._r_hat[:, 1] * self._spring

        # Gently restore tangential speed toward Keplerian orbital speed v_orb = sqrt(g_eff / r)
        np.maximum(self._r_mag, self._r_min, out=self._denom)
        np.divide(np.float32(g_eff), self._denom, out=self._v_orb)
        np.sqrt(self._v_orb, out=self._v_orb)
        np.subtract(self._v_orb, self._v_tan, out=self._tan_force)
        self._tan_force *= np.float32(2.5)

        out[:, 0] -= self._r_hat[:, 1] * self._tan_force
        out[:, 1] += self._r_hat[:, 0] * self._tan_force

    def _verlet_step(self, g_eff: float, dt: float) -> None:
        """Advance 12 bodies via Velocity Verlet with inner exclusion and bounds guards."""
        dt_f = np.float32(dt)
        half_dt2 = np.float32(0.5 * dt * dt)
        half_dt = np.float32(0.5 * dt)

        self._pos += self._vel * dt_f + self._acc * half_dt2
        self._compute_accel(self._pos, self._vel, g_eff, out=self._new_acc)
        self._vel += (self._acc + self._new_acc) * half_dt
        np.copyto(self._acc, self._new_acc)

        # Safety guard against extreme divergence or NaN
        if not np.all(np.isfinite(self._pos)) or not np.all(np.isfinite(self._vel)):
            self.reset()
            return

        np.multiply(self._pos[:, 0], self._pos[:, 0], out=self._r2)
        self._r2 += self._pos[:, 1] * self._pos[:, 1]

        # Inner exclusion barrier: never let planets cross inside r_min > R_sun
        r_min_sq = float(self._r_min * self._r_min)
        too_close = self._r2 < r_min_sq
        if np.any(too_close):
            r_cur = np.sqrt(np.maximum(1e-8, self._r2[too_close]))
            rx = self._pos[too_close, 0] / r_cur
            ry = self._pos[too_close, 1] / r_cur
            self._pos[too_close, 0] = rx * self._r_min
            self._pos[too_close, 1] = ry * self._r_min

            # Zero inward radial velocity and preserve/restore prograde tangential speed
            vr = np.maximum(0.0, rx * self._vel[too_close, 0] + ry * self._vel[too_close, 1])
            vt_min = float(math.sqrt(g_eff / float(self._r_min)))
            vt = np.maximum(vt_min, -ry * self._vel[too_close, 0] + rx * self._vel[too_close, 1])
            self._vel[too_close, 0] = rx * vr - ry * vt
            self._vel[too_close, 1] = ry * vr + rx * vt

        too_far = self._r2 > 1.5625  # r > 1.25
        if np.any(too_far):
            scale = np.float32(1.25) / np.sqrt(self._r2[too_far])
            self._pos[too_far, 0] *= scale
            self._pos[too_far, 1] *= scale
            self._vel[too_far] *= np.float32(0.85)

    def _append_trail(self) -> None:
        """Append current body positions into circular trail buffer."""
        self._trail[:, self._head, :] = self._pos
        self._head = (self._head + 1) % self._trail_len
        if self._count < self._trail_len:
            self._count += 1

    def iter_trail_indices(self) -> list[tuple[int, int]]:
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
        chroma: NDArray[object] | None = None,
        bass: float = 0.0,
        treble: float = 0.0,
        beat_triggered: bool = False,
        beat_intensity: float = 0.0,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Step 12-body orbital physics and render trails, planets, star, and shockwave."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        dt_safe = min(0.25, max(1e-4, dt))
        bass_c = min(1.0, max(0.0, bass))
        treble_c = min(1.0, max(0.0, treble))
        beat_c = min(1.0, max(0.0, beat_intensity))

        if chroma is not None and len(chroma) >= NUM_BODIES:
            c_arr = np.clip(np.asarray(chroma[:NUM_BODIES], dtype=np.float32), 0.0, 1.0)
        else:
            c_arr = np.zeros(NUM_BODIES, dtype=np.float32)

        # Update body brightness intensities (active pitch classes ignite, silent dim)
        target_int = np.clip(0.15 + 0.85 * c_arr + 0.15 * treble_c, 0.15, 1.0).astype(np.float32)
        self._intensities += np.float32(0.35) * (target_int - self._intensities)

        if animate:
            g_eff = self._g_base * (1.0 + 1.15 * bass_c)
            if beat_triggered:
                self._shock_r = 0.06
                self._shock_alpha = 1.0
                # Tangential impulse on loudest active pitch classes
                if float(np.max(c_arr)) > 0.1:
                    top_mask = c_arr >= 0.5 * float(np.max(c_arr))
                    r_mag = np.maximum(0.1, np.sqrt(np.sum(self._pos * self._pos, axis=1)))
                    tx = -self._pos[top_mask, 1] / r_mag[top_mask]
                    ty = self._pos[top_mask, 0] / r_mag[top_mask]
                    self._vel[top_mask, 0] += tx * np.float32(0.35)
                    self._vel[top_mask, 1] += ty * np.float32(0.35)

            substeps = max(1, min(8, math.ceil(dt_safe / 0.0125)))
            sub_dt = dt_safe / substeps
            for _ in range(substeps):
                self._verlet_step(g_eff, sub_dt)
            self._append_trail()

            if self._shock_alpha > 0.02:
                self._shock_r += dt_safe * 1.45
                self._shock_alpha *= float(math.exp(-3.2 * dt_safe))
            else:
                self._shock_alpha = 0.0

            self._star_phase += dt_safe * 2.5

        scale = min(sub_w, sub_h) * 0.45
        cx = sub_w * 0.5
        cy = sub_h * 0.5
        masks = self._canvas._masks
        fg = self._canvas._fg

        # 1. Vectorized trail scatter across all 12 bodies
        n_pts = self._count
        if n_pts > 0:
            sx_pts = np.clip(
                np.rint(cx + self._trail[:, :n_pts, 0] * scale).astype(np.intp),
                0,
                sub_w - 1,
            )
            sy_pts = np.clip(
                np.rint(cy - self._trail[:, :n_pts, 1] * scale).astype(np.intp),
                0,
                sub_h - 1,
            )

            start = (self._head - n_pts) % self._trail_len
            for age in range(n_pts):
                t_idx = (start + age) % self._trail_len
                age_frac = (age + 1) / n_pts
                col_sx = sx_pts[:, t_idx]
                col_sy = sy_pts[:, t_idx]
                np.bitwise_or.at(
                    masks, (col_sy >> 2, col_sx >> 1), _BIT_LUT[col_sx & 1, col_sy & 3]
                )
                # Age-faded color scaled by planet intensity
                fg_vals = np.clip(
                    np.rint((0.12 + 0.88 * age_frac * self._intensities) * (PALETTE_SIZE - 1)),
                    0,
                    PALETTE_SIZE - 1,
                ).astype(np.int16)
                fg[col_sy >> 2, col_sx >> 1] = fg_vals

        # 2. Planet core dot clusters
        for i in range(NUM_BODIES):
            px = int(round(cx + float(self._pos[i, 0]) * scale))
            py = int(round(cy - float(self._pos[i, 1]) * scale))
            fg_idx = lut.quantize_level(float(self._intensities[i]))
            self._canvas.set_pixel(px, py, fg_idx)
            if self._intensities[i] > 0.45:
                self._canvas.set_pixel(px + 1, py, fg_idx)
                self._canvas.set_pixel(px - 1, py, fg_idx)
                self._canvas.set_pixel(px, py + 1, fg_idx)
                self._canvas.set_pixel(px, py - 1, fg_idx)

        # 3. Pulsing central star
        star_r = max(1.5, (2.2 + 1.8 * bass_c + 0.6 * math.sin(self._star_phase)) * (scale / 35.0))
        star_fg = lut.quantize_level(min(1.0, 0.55 + 0.45 * max(bass_c, beat_c)))
        ir = max(1, int(round(star_r)))
        cxi, cyi = int(round(cx)), int(round(cy))
        for dy in range(-ir, ir + 1):
            for dx in range(-ir, ir + 1):
                if dx * dx + dy * dy <= ir * ir:
                    self._canvas.set_pixel(cxi + dx, cyi + dy, star_fg)

        # 4. Expanding beat shockwave ring
        if self._shock_alpha > 0.05 and self._shock_r < 1.35:
            shock_fg = lut.quantize_level(self._shock_alpha)
            sr_px = self._shock_r * scale
            steps = 36
            for s in range(steps):
                ang = (2.0 * math.pi * s) / steps
                sx = int(round(cx + math.cos(ang) * sr_px))
                sy = int(round(cy - math.sin(ang) * sr_px))
                self._canvas.set_pixel(sx, sy, shock_fg)

        self._canvas.blit_to(grid, row_offset=row_offset)
