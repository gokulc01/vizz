"""DOOM Fire Spectrum: dynamic audio-reactive inferno on HalfBlockCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import HalfBlockCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT

_NUM_SPARKS = 56


class DoomFireView:
    """Vectorized audio-reactive DOOM fire with beat plumes, wind shear, and sparks."""

    def __init__(self, width: int = 80, height: int = 24, *, seed: int = 1337) -> None:
        self._rng = np.random.default_rng(seed)
        self._canvas = HalfBlockCanvas(width, height)
        self._fire: NDArray[np.int16] = np.zeros((0, 0), dtype=np.int16)
        self._row_idx: NDArray[np.intp] = np.zeros((0, 0), dtype=np.intp)
        self._col_idx: NDArray[np.intp] = np.zeros((0, 0), dtype=np.intp)
        self._src_col: NDArray[np.intp] = np.zeros((0, 0), dtype=np.intp)
        self._plume_x: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._plume_g: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

        # Precomputed non-linear heat contrast curve (gamma=1.4).
        idx = np.arange(PALETTE_SIZE, dtype=np.float32) / np.float32(max(1, PALETTE_SIZE - 1))
        self._gamma_lut: NDArray[np.int16] = np.clip(
            np.rint(np.power(idx, np.float32(1.4)) * np.float32(PALETTE_SIZE - 1)),
            0,
            PALETTE_SIZE - 1,
        ).astype(np.int16)

        # Preallocated rising ember spark pool.
        self._sx: NDArray[np.float32] = np.zeros(_NUM_SPARKS, dtype=np.float32)
        self._sy: NDArray[np.float32] = np.zeros(_NUM_SPARKS, dtype=np.float32)
        self._svx: NDArray[np.float32] = np.zeros(_NUM_SPARKS, dtype=np.float32)
        self._svy: NDArray[np.float32] = np.zeros(_NUM_SPARKS, dtype=np.float32)
        self._life: NDArray[np.float32] = np.zeros(_NUM_SPARKS, dtype=np.float32)
        self._spark_head: int = 0

        self._step_accum: float = 0.0
        self._wind_t: float = 0.0
        self._plume_cooldown: int = 0
        self._ensure_size(width, height)

    def _ensure_size(self, width: int, plot_height: int) -> None:
        self._canvas.resize(width, plot_height)
        sub_h = self._canvas.sub_height
        if self._fire.shape != (sub_h, width):
            self._fire = np.zeros((sub_h, width), dtype=np.int16)
            self._plume_x = np.arange(width, dtype=np.float32)
            self._plume_g = np.zeros(width, dtype=np.float32)
            self._life.fill(0.0)
            if sub_h > 1:
                self._row_idx = np.arange(sub_h - 1, dtype=np.intp)[:, None]
                self._col_idx = np.arange(width, dtype=np.intp)[None, :]
                self._src_col = np.zeros((sub_h - 1, width), dtype=np.intp)
            else:
                self._row_idx = np.zeros((0, 0), dtype=np.intp)
                self._col_idx = np.zeros((0, 0), dtype=np.intp)
                self._src_col = np.zeros((0, 0), dtype=np.intp)

    def _spawn_sparks(
        self, count: int, *, cx: int, w: int, sub_h: int, wind_bias: float, treble: float
    ) -> None:
        """Spawn rising ember sparks into the preallocated circular pool."""
        for _ in range(count):
            i = self._spark_head
            self._spark_head = (self._spark_head + 1) % _NUM_SPARKS
            jitter_x = float(self._rng.uniform(-max(3.0, w * 0.12), max(3.0, w * 0.12)))
            self._sx[i] = min(float(w - 1), max(0.0, cx + jitter_x))
            self._sy[i] = float(max(0, sub_h - 2))
            self._svx[i] = float(wind_bias * 5.0 + self._rng.uniform(-6.0, 6.0))
            self._svy[i] = float(-(16.0 + 26.0 * treble + self._rng.uniform(0.0, 10.0)))
            self._life[i] = 1.0

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
        *,
        lut: ThemeLUT,
        bass: float | None = None,
        mid: float | None = None,
        treble: float | None = None,
        beat_triggered: bool = False,
        beat_intensity: float = 0.0,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        step: bool = True,
    ) -> None:
        """Seed FFT fuel, advect dynamic fire + beat plumes + sparks, and blit."""
        _ = lut  # Active theme is applied via HalfBlockCanvas indices during FrameRenderer emit.
        plot_height = max(1, grid.height - row_offset)
        self._ensure_size(grid.width, plot_height)
        sub_h, w = self._fire.shape

        n = min(w, len(bins))
        bin_arr = np.asarray(bins[:n], dtype=np.float32) if n > 0 else np.zeros(0, dtype=np.float32)
        if bass is None:
            bass_c = float(np.mean(bin_arr[: max(1, n // 5)])) if n > 0 else 0.0
        else:
            bass_c = float(bass)
        if mid is None:
            mid_c = float(np.mean(bin_arr[n // 5 : max(2, (3 * n) // 5)])) if n > 2 else bass_c
        else:
            mid_c = float(mid)
        if treble is None:
            treble_c = float(np.mean(bin_arr[(3 * n) // 5 :])) if n > 2 else 0.0
        else:
            treble_c = float(treble)

        bass_c = min(1.0, max(0.0, bass_c))
        mid_c = min(1.0, max(0.0, mid_c))
        treble_c = min(1.0, max(0.0, treble_c))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))
        dt_c = min(0.25, max(0.0, float(dt)))

        n_steps = 0
        if step and sub_h >= 2 and w >= 1:
            if self._plume_cooldown > 0:
                self._plume_cooldown -= 1

            # Bass boosts convection cadence and lowers cooling so flames surge upward.
            cadence = (0.75 + 0.85 * bass_c + 0.65 * beat_c) * (dt_c * 60.0)
            self._step_accum += min(3.0, max(0.0, cadence))
            n_steps = int(self._step_accum)
            self._step_accum -= n_steps

            # Noise-gated bottom-row FFT fuel creates dark convection pockets between tongues.
            if n > 0:
                boost = np.float32(1.0 + 0.38 * beat_c + 0.20 * bass_c)
                gated = np.where(bin_arr >= np.float32(0.12), bin_arr, np.float32(0.0))
                seeded = np.clip(
                    np.rint(gated * boost * np.float32(PALETTE_SIZE - 1)),
                    0,
                    PALETTE_SIZE - 1,
                ).astype(np.int16)
                self._fire[-1, :n] = seeded
                if n < w:
                    self._fire[-1, n:] = 0
            else:
                self._fire[-1, :] = 0

            # Multi-row Gaussian fireball plume on beat_triggered.
            dom_col = int(np.argmax(bin_arr)) if n > 0 else w // 2
            if beat_triggered and self._plume_cooldown == 0:
                plume_rows = min(5, sub_h)
                np.subtract(self._plume_x, np.float32(dom_col), out=self._plume_g)
                np.multiply(self._plume_g, self._plume_g, out=self._plume_g)
                np.multiply(self._plume_g, np.float32(-1.0 / (2.0 * 25.0)), out=self._plume_g)
                np.exp(self._plume_g, out=self._plume_g)
                for r_off in range(plume_rows):
                    row_scale = np.float32(
                        (0.65 + 0.35 * (r_off / max(1, plume_rows - 1))) * (PALETTE_SIZE - 1)
                    )
                    row_add = np.rint(self._plume_g * row_scale).astype(np.int16)
                    np.maximum(
                        self._fire[sub_h - 1 - r_off, :],
                        row_add,
                        out=self._fire[sub_h - 1 - r_off, :],
                    )
                self._plume_cooldown = 6

            # Dynamic crosswind shear & treble turbulence.
            self._wind_t += dt_c * (1.2 + 2.6 * mid_c)
            wind_bias = math.sin(self._wind_t) * (0.45 + 1.45 * mid_c)
            wind_shift = int(round(wind_bias))
            turb = 2 if treble_c > 0.42 else 1
            hi_decay = max(2, int(round(5.0 - 3.0 * max(bass_c, 0.5 * beat_c))))

            for _ in range(n_steps):
                decay = self._rng.integers(0, hi_decay, size=(sub_h - 1, w), dtype=np.int16)
                wind = self._rng.integers(-turb, turb + 1, size=(sub_h - 1, w), dtype=np.int16)
                np.add(self._col_idx, wind, out=self._src_col)
                if wind_shift != 0:
                    self._src_col += wind_shift
                np.clip(self._src_col, 0, w - 1, out=self._src_col)
                np.subtract(
                    self._fire[1:, :][self._row_idx, self._src_col],
                    decay,
                    out=self._fire[:-1, :],
                )
                np.maximum(0, self._fire[:-1, :], out=self._fire[:-1, :])

            # Rising ember sparks on treble/beat peaks.
            if beat_triggered:
                self._spawn_sparks(
                    4, cx=dom_col, w=w, sub_h=sub_h, wind_bias=wind_bias, treble=treble_c
                )
            elif treble_c > 0.45:
                self._spawn_sparks(
                    2, cx=dom_col, w=w, sub_h=sub_h, wind_bias=wind_bias, treble=treble_c
                )

            alive = self._life > 0.0
            if np.any(alive):
                self._sx[alive] += (self._svx[alive] + np.float32(wind_bias * 4.0)) * np.float32(
                    dt_c
                )
                self._sy[alive] += self._svy[alive] * np.float32(dt_c)
                self._life[alive] -= np.float32(dt_c * 1.45)
                oob = (
                    (self._life <= 0.0)
                    | (self._sx < 0.0)
                    | (self._sx >= float(w))
                    | (self._sy < 0.0)
                    | (self._sy >= float(sub_h))
                )
                self._life[oob] = 0.0

        # Apply non-linear heat contrast curve directly into HalfBlockCanvas.
        np.take(self._gamma_lut, self._fire, out=self._canvas._pixels)
        self._canvas._pixels[self._fire <= 1] = BG_DEFAULT

        # Overlay active glowing sparks above the flame body.
        alive_sparks = self._life > 0.0
        if np.any(alive_sparks):
            sx_i = np.clip(np.rint(self._sx[alive_sparks]).astype(np.intp), 0, max(0, w - 1))
            sy_i = np.clip(np.rint(self._sy[alive_sparks]).astype(np.intp), 0, max(0, sub_h - 1))
            s_val = np.clip(
                np.rint((0.55 + 0.45 * self._life[alive_sparks]) * (PALETTE_SIZE - 1)),
                2,
                PALETTE_SIZE - 1,
            ).astype(np.int16)
            self._canvas._pixels[sy_i, sx_i] = np.maximum(self._canvas._pixels[sy_i, sx_i], s_val)

        self._canvas.blit_to(grid, row_offset=row_offset)
