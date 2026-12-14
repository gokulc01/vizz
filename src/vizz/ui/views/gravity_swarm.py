"""Spectral Gravity Swarm: 2048 Braille stardust particles & 8 FFT gravity wells."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import _BIT_LUT, BrailleCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT

NUM_WELLS = 8
NUM_PARTICLES = 2048
_WELL_RING_ANGLES = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False, dtype=np.float32)
_WELL_RING_COS = np.cos(_WELL_RING_ANGLES).astype(np.float32)
_WELL_RING_SIN = np.sin(_WELL_RING_ANGLES).astype(np.float32)
_BAND_TILT = np.linspace(0.75, 1.35, NUM_WELLS, dtype=np.float32)


class GravitySwarmView:
    """Vectorized 2048-particle swarm orbiting 8 vertically-drifting FFT wells."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        num_particles: int = NUM_PARTICLES,
        seed: int = 4242,
    ) -> None:
        self._n = max(64, num_particles)
        self._k = NUM_WELLS
        self._canvas = BrailleCanvas(width, height)
        rng = np.random.default_rng(seed)

        n = self._n
        k = self._k

        # Particle state in normalized [-1, 1]^2 space.
        self._px: NDArray[np.float32] = rng.uniform(-0.92, 0.92, size=n).astype(np.float32)
        self._py: NDArray[np.float32] = rng.uniform(-0.85, 0.85, size=n).astype(np.float32)
        self._vx: NDArray[np.float32] = rng.normal(0.0, 0.12, size=n).astype(np.float32)
        self._vy: NDArray[np.float32] = rng.normal(0.0, 0.12, size=n).astype(np.float32)
        # Per-particle dispersion prevents trajectory synchronization and clumping.
        self._p_response: NDArray[np.float32] = rng.uniform(0.72, 1.35, size=n).astype(np.float32)
        self._p_swirl: NDArray[np.float32] = rng.uniform(0.65, 1.35, size=n).astype(np.float32)
        self._p_phase: NDArray[np.float32] = rng.uniform(0.0, 2.0 * math.pi, size=n).astype(
            np.float32
        )
        self._curl_ang: NDArray[np.float32] = np.zeros(n, dtype=np.float32)

        # 8 fixed-X, static frequency wells inset from both walls for full halo clearance.
        self._wx: NDArray[np.float32] = np.linspace(-0.70, 0.70, k, dtype=np.float32)
        self._wy: NDArray[np.float32] = np.zeros(k, dtype=np.float32)
        self._well_mass: NDArray[np.float32] = np.full(k, 0.08, dtype=np.float32)
        self._band_smooth: NDArray[np.float32] = np.zeros(k, dtype=np.float32)
        self._band_avg: NDArray[np.float32] = np.zeros(k, dtype=np.float32)
        self._band_score: NDArray[np.float32] = np.zeros(k, dtype=np.float32)
        self._well_phases: NDArray[np.float32] = np.linspace(
            0.0, 2.0 * math.pi, k, endpoint=False, dtype=np.float32
        )
        self._well_freqs: NDArray[np.float32] = np.array(
            [0.55, 0.72, 0.63, 0.81, 0.68, 0.91, 0.59, 0.77], dtype=np.float32
        )
        self._drift_t: float = 0.0
        self._repel: float = 0.0
        self._beat_cooldown: int = 0

        # Preallocated (N, K) and (N,) scratch buffers for zero per-frame allocations.
        self._dx: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._dy: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._dist2: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._inv_d: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._r2_core: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._mag: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._fx: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._fy: NDArray[np.float32] = np.zeros((n, k), dtype=np.float32)
        self._ax: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._ay: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._speed2: NDArray[np.float32] = np.zeros(n, dtype=np.float32)
        self._sx: NDArray[np.intp] = np.zeros(n, dtype=np.intp)
        self._sy: NDArray[np.intp] = np.zeros(n, dtype=np.intp)
        self._p_fg: NDArray[np.int16] = np.zeros(n, dtype=np.int16)
        self._valid: NDArray[np.bool_] = np.zeros(n, dtype=np.bool_)
        self._band_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)

    @property
    def well_x(self) -> NDArray[np.float32]:
        """Fixed normalized X positions of the 8 frequency wells."""
        return self._wx

    @property
    def well_y(self) -> NDArray[np.float32]:
        """Current normalized Y positions of the 8 frequency wells."""
        return self._wy

    @property
    def well_mass(self) -> NDArray[np.float32]:
        """Current gravitational masses of the 8 frequency wells."""
        return self._well_mass

    def _update_wells(self, bins: NDArray[object], *, dt: float) -> None:
        """Update 8 band masses and vertical well positions (X stays fixed)."""
        n_bins = len(bins)
        if n_bins > 0:
            arr = np.asarray(bins, dtype=np.float32)
            # Split spectrum into 8 balanced bands.
            edges = np.linspace(0, n_bins, self._k + 1, dtype=np.intp)
            for idx in range(self._k):
                lo, hi = int(edges[idx]), int(edges[idx + 1])
                energy = float(np.mean(arr[lo:hi])) if hi > lo else 0.0
                energy = min(1.0, max(0.0, energy))
                self._band_smooth[idx] += np.float32(
                    0.35 * (energy - float(self._band_smooth[idx]))
                )
        else:
            self._band_smooth *= np.float32(0.9)

        self._drift_t += dt
        self._well_mass.fill(0.0)
        self._band_avg += np.float32(0.02) * (self._band_smooth - self._band_avg)
        if float(np.max(self._band_smooth)) >= 0.015:
            # Score bands by perceptual tilt + surge above slow average so mids/highs win too.
            np.subtract(self._band_smooth, self._band_avg, out=self._band_score)
            np.maximum(np.float32(0.0), self._band_score, out=self._band_score)
            np.multiply(self._band_score, np.float32(1.6), out=self._band_score)
            self._band_score += self._band_smooth * _BAND_TILT
            dom = int(np.argmax(self._band_score))
            e = float(self._band_smooth[dom])
            self._well_mass[dom] = np.float32(0.08 + 1.85 * (e**1.1))

    def _step_particles(self, *, dt: float) -> None:
        """Advance particle positions & velocities with repulsive-core gravity + swirl."""
        eps2 = np.float32(0.022)
        core_eps2 = np.float32(0.010)
        core_base = np.float32(0.026)
        swirl = np.float32(0.42)
        g_sign = np.float32(1.0 - 2.1 * self._repel)
        drag = np.float32(math.exp(-0.38 * dt))
        dt_f = np.float32(dt)
        max_vel = np.float32(2.4)

        # dx = wx[None, :] - px[:, None], dy = wy[None, :] - py[:, None]
        np.subtract(self._wx[None, :], self._px[:, None], out=self._dx)
        np.subtract(self._wy[None, :], self._py[:, None], out=self._dy)

        # r^2 = dx^2 + dy^2
        np.multiply(self._dx, self._dx, out=self._dist2)
        np.multiply(self._dy, self._dy, out=self._fx)
        np.add(self._dist2, self._fx, out=self._dist2)

        # Attractive term: mag = M_k / (r^2 + eps2)
        np.add(self._dist2, eps2, out=self._fx)
        np.divide(self._well_mass[None, :], self._fx, out=self._mag)

        # Repulsive inner core: core_repel = (r2_core * M_k) / (r^2 + core_eps2)^2
        np.multiply(self._well_mass[None, :], np.float32(0.45), out=self._fy)
        np.add(self._fy, np.float32(1.0), out=self._fy)
        np.multiply(self._fy, core_base, out=self._fy)
        np.multiply(self._fy, self._p_response[:, None], out=self._r2_core)
        np.multiply(self._r2_core, self._well_mass[None, :], out=self._r2_core)

        np.add(self._dist2, core_eps2, out=self._fx)
        np.multiply(self._fx, self._fx, out=self._fx)
        np.divide(self._r2_core, self._fx, out=self._r2_core)

        # Net radial factor: inv_d = mag * g_sign - core_repel
        np.multiply(self._mag, g_sign, out=self._inv_d)
        np.subtract(self._inv_d, self._r2_core, out=self._inv_d)

        # Tangential swirl factor: mag * swirl * p_swirl
        np.multiply(self._mag, swirl, out=self._mag)
        np.multiply(self._mag, self._p_swirl[:, None], out=self._mag)

        # Radial attraction/repulsion + tangential swirl (-dy, dx).
        np.multiply(self._dx, self._inv_d, out=self._fx)
        np.multiply(self._dy, self._mag, out=self._fy)
        np.subtract(self._fx, self._fy, out=self._fx)
        np.sum(self._fx, axis=1, out=self._ax)

        np.multiply(self._dy, self._inv_d, out=self._fy)
        np.multiply(self._dx, self._mag, out=self._dist2)
        np.add(self._fy, self._dist2, out=self._fy)
        np.sum(self._fy, axis=1, out=self._ay)

        # Gentle continuous per-particle curl nudge prevents silent clumping.
        np.add(self._p_phase, np.float32(self._drift_t * 0.9), out=self._curl_ang)
        np.cos(self._curl_ang, out=self._speed2)
        np.sin(self._curl_ang, out=self._curl_ang)
        np.multiply(self._speed2, np.float32(0.08), out=self._speed2)
        np.multiply(self._curl_ang, np.float32(0.08), out=self._curl_ang)
        np.add(self._ax, self._speed2, out=self._ax)
        np.add(self._ay, self._curl_ang, out=self._ay)

        # Symplectic Euler step + drag + velocity clamp.
        np.multiply(self._ax, dt_f, out=self._ax)
        np.multiply(self._ay, dt_f, out=self._ay)
        np.add(self._vx, self._ax, out=self._vx)
        np.add(self._vy, self._ay, out=self._vy)
        np.multiply(self._vx, drag, out=self._vx)
        np.multiply(self._vy, drag, out=self._vy)
        np.clip(self._vx, -max_vel, max_vel, out=self._vx)
        np.clip(self._vy, -max_vel, max_vel, out=self._vy)

        np.multiply(self._vx, dt_f, out=self._ax)
        np.multiply(self._vy, dt_f, out=self._ay)
        np.add(self._px, self._ax, out=self._px)
        np.add(self._py, self._ay, out=self._py)

        # Soft boundary containment in [-0.98, 0.98]^2.
        over_r = self._px > 0.98
        over_l = self._px < -0.98
        self._vx[over_r | over_l] *= np.float32(-0.65)
        np.clip(self._px, np.float32(-0.98), np.float32(0.98), out=self._px)

        over_b = self._py > 0.94
        over_t = self._py < -0.94
        self._vy[over_b | over_t] *= np.float32(-0.65)
        np.clip(self._py, np.float32(-0.94), np.float32(0.94), out=self._py)

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
        *,
        bass: float = 0.0,
        beat_triggered: bool = False,
        beat_intensity: float = 0.0,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Step frequency wells and particle swarm, then scatter crisp Braille dots."""
        _ = (bass, lut)
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        dt_safe = min(0.25, max(1e-4, float(dt)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))

        if animate:
            if self._beat_cooldown > 0:
                self._beat_cooldown -= 1
            if beat_triggered and self._beat_cooldown == 0:
                self._repel = min(1.0, max(0.75, beat_c))
                self._beat_cooldown = 10

            self._update_wells(bins, dt=dt_safe)

            substeps = max(1, min(4, math.ceil(dt_safe / 0.02)))
            sub_dt = dt_safe / substeps
            for _ in range(substeps):
                self._step_particles(dt=sub_dt)

            self._repel *= math.exp(-10.0 * dt_safe)

        # Map particles in [-1, 1]^2 to Braille pixel coordinates in one vectorized pass.
        half_w = np.float32((sub_w - 1) * 0.5)
        half_h = np.float32((sub_h - 1) * 0.5)
        np.add(self._px, np.float32(1.0), out=self._ax)
        np.multiply(self._ax, half_w, out=self._ax)
        np.rint(self._ax, out=self._ax)
        np.copyto(self._sx, self._ax, casting="unsafe")

        np.add(self._py, np.float32(1.0), out=self._ay)
        np.multiply(self._ay, half_h, out=self._ay)
        np.rint(self._ay, out=self._ay)
        np.copyto(self._sy, self._ay, casting="unsafe")

        # Speed-based Truecolor palette mapping.
        np.multiply(self._vx, self._vx, out=self._speed2)
        np.multiply(self._vy, self._vy, out=self._ax)
        np.add(self._speed2, self._ax, out=self._speed2)
        np.sqrt(self._speed2, out=self._speed2)
        np.multiply(self._speed2, np.float32(0.55), out=self._speed2)
        np.add(self._speed2, np.float32(0.18), out=self._speed2)
        np.clip(self._speed2, np.float32(0.12), np.float32(1.0), out=self._speed2)
        np.multiply(self._speed2, np.float32(PALETTE_SIZE - 1), out=self._speed2)
        np.rint(self._speed2, out=self._speed2)
        np.copyto(self._p_fg, self._speed2, casting="unsafe")

        np.greater_equal(self._sx, 0, out=self._valid)
        self._valid &= self._sx < sub_w
        self._valid &= self._sy >= 0
        self._valid &= self._sy < sub_h

        vx = self._sx[self._valid]
        vy = self._sy[self._valid]
        masks = self._canvas._masks
        fg = self._canvas._fg
        np.bitwise_or.at(masks, (vy >> 2, vx >> 1), _BIT_LUT[vx & 1, vy & 3])
        fg[vy >> 2, vx >> 1] = self._p_fg[self._valid]

        # Crisp marker dot-ring at each active frequency well.
        for idx in range(self._k):
            wcx = (float(self._wx[idx]) + 1.0) * float(half_w)
            wcy = (float(self._wy[idx]) + 1.0) * float(half_h)
            e = float(self._band_smooth[idx])
            well_fg = min(PALETTE_SIZE - 1, max(0, int((0.35 + 0.65 * e) * (PALETTE_SIZE - 1))))
            ring_r = 1.5 + 3.0 * e
            rx = np.rint(wcx + _WELL_RING_COS * ring_r).astype(np.intp)
            ry = np.rint(wcy + _WELL_RING_SIN * ring_r).astype(np.intp)
            ok = (rx >= 0) & (rx < sub_w) & (ry >= 0) & (ry < sub_h)
            if np.any(ok):
                okx = rx[ok]
                oky = ry[ok]
                np.bitwise_or.at(masks, (oky >> 2, okx >> 1), _BIT_LUT[okx & 1, oky & 3])
                fg[oky >> 2, okx >> 1] = well_fg

        self._canvas.blit_to(grid, row_offset=row_offset)
