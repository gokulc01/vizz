"""Moire Wave Interference: overlapping concentric emitters on HalfBlockCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import HalfBlockCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT

_EMITTER_FREQ_MULTS: tuple[float, float, float] = (1.0, 1.07, 0.93)
_EMITTER_PHASE_OFFSETS: tuple[float, float, float] = (0.0, 2.094, 4.188)


class MoireView:
    """Zero-allocation vectorized Moire interference view rendered via half-blocks."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._canvas = HalfBlockCanvas(width, height)
        self._x: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._y: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._dx: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._dy: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._dist: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._wave: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._accum: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._u: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._dark_mask: NDArray[np.bool_] = np.zeros((0, 0), dtype=np.bool_)

        self._orbit_t: float = 0.0
        self._wave_phase: float = 0.0
        self._ripple: float = 0.0
        self._polarity: float = 1.0
        self._beat_cooldown: int = 0
        self._ensure_size(width, height)

    def _ensure_size(self, width: int, plot_height: int) -> None:
        self._canvas.resize(width, plot_height)
        sub_h = self._canvas.sub_height
        if self._x.shape == (sub_h, width):
            return

        scale = max(1.0, min(width, sub_h) * 0.5)
        x_vec = (
            (np.arange(width, dtype=np.float32) - np.float32((width - 1) * 0.5)) / scale
        ).astype(np.float32)
        y_vec = (
            (np.arange(sub_h, dtype=np.float32) - np.float32((sub_h - 1) * 0.5)) / scale
        ).astype(np.float32)
        xx, yy = np.meshgrid(x_vec, y_vec)

        shape = (sub_h, width)
        self._x = xx.astype(np.float32)
        self._y = yy.astype(np.float32)
        self._dx = np.zeros(shape, dtype=np.float32)
        self._dy = np.zeros(shape, dtype=np.float32)
        self._dist = np.zeros(shape, dtype=np.float32)
        self._wave = np.zeros(shape, dtype=np.float32)
        self._accum = np.zeros(shape, dtype=np.float32)
        self._u = np.zeros(shape, dtype=np.float32)
        self._dark_mask = np.zeros(shape, dtype=np.bool_)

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
    ) -> None:
        """Render Moire interference fringes onto ``grid``."""
        _ = lut  # Active theme is applied via HalfBlockCanvas indices during FrameRenderer emit.
        plot_height = max(1, grid.height - row_offset)
        self._ensure_size(grid.width, plot_height)

        bass_c = min(1.0, max(0.0, float(bass)))
        mid_c = min(1.0, max(0.0, float(mid)))
        treble_c = min(1.0, max(0.0, float(treble)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))
        dt_c = min(0.1, max(0.0, float(dt)))

        if animate:
            if self._beat_cooldown > 0:
                self._beat_cooldown -= 1
            if beat_triggered:
                self._ripple = min(1.0, self._ripple + 0.9)
                if self._beat_cooldown == 0:
                    self._polarity *= -1.0
                    self._beat_cooldown = 16

            self._orbit_t += dt_c * (0.35 + 1.15 * mid_c + 0.45 * beat_c)
            self._wave_phase += dt_c * (1.2 + 3.2 * bass_c + 2.4 * beat_c + 2.0 * self._ripple)
            self._ripple *= math.exp(-6.0 * dt_c)

        orbit_amp = 0.42 + 0.35 * bass_c + 0.18 * beat_c
        t = self._orbit_t
        centers = (
            (orbit_amp * 0.85 * math.sin(t), orbit_amp * 0.65 * math.cos(t * 1.31)),
            (
                orbit_amp * 0.90 * math.cos(t * 0.77 + 2.1),
                orbit_amp * 0.70 * math.sin(t * 1.13 + 0.8),
            ),
            (
                orbit_amp * 0.75 * math.sin(t * 1.49 + 4.2),
                orbit_amp * 0.60 * math.cos(t * 0.89 + 3.1),
            ),
        )

        base_freq = 13.5 + 9.5 * treble_c
        self._accum.fill(0.0)
        for (cx, cy), f_mult, p_off in zip(
            centers, _EMITTER_FREQ_MULTS, _EMITTER_PHASE_OFFSETS, strict=True
        ):
            np.subtract(self._x, np.float32(cx), out=self._dx)
            np.subtract(self._y, np.float32(cy), out=self._dy)
            np.multiply(self._dx, self._dx, out=self._dx)
            np.multiply(self._dy, self._dy, out=self._dy)
            np.add(self._dx, self._dy, out=self._dist)
            np.sqrt(self._dist, out=self._dist)

            np.multiply(self._dist, np.float32(base_freq * f_mult), out=self._wave)
            np.subtract(self._wave, np.float32(self._wave_phase + p_off), out=self._wave)
            np.sin(self._wave, out=self._wave)
            np.add(self._accum, self._wave, out=self._accum)

        if self._polarity < 0.0:
            np.negative(self._accum, out=self._accum)

        # Map [-3, 3] -> [0, 1] and square for crisp bright fringes & dark troughs.
        np.multiply(self._accum, np.float32(1.0 / 6.0), out=self._accum)
        np.add(self._accum, np.float32(0.5), out=self._accum)
        np.clip(self._accum, np.float32(0.0), np.float32(1.0), out=self._accum)
        np.multiply(self._accum, self._accum, out=self._accum)

        # Quantize into 8 clean theme steps for low-bandwidth SGR color runs.
        np.multiply(self._accum, np.float32(0.82 + 0.18 * treble_c), out=self._u)
        np.clip(self._u, np.float32(0.0), np.float32(1.0), out=self._u)
        np.multiply(self._u, np.float32(7.0), out=self._u)
        np.rint(self._u, out=self._u)
        np.multiply(self._u, np.float32((PALETTE_SIZE - 1) / 7.0), out=self._u)
        np.rint(self._u, out=self._u)

        np.copyto(self._canvas._pixels, self._u, casting="unsafe")
        np.less(self._accum, np.float32(0.36), out=self._dark_mask)
        self._canvas._pixels[self._dark_mask] = BG_DEFAULT
        self._canvas.blit_to(grid, row_offset=row_offset)
