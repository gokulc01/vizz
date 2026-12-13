"""DOOM Fire Spectrum: FFT-seeded cellular automaton flame on HalfBlockCanvas."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import HalfBlockCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT


class DoomFireView:
    """Vectorized DOOM-style cellular automaton flame seeded by FFT energy."""

    def __init__(self, width: int = 80, height: int = 24, *, seed: int = 1337) -> None:
        self._rng = np.random.default_rng(seed)
        self._canvas = HalfBlockCanvas(width, height)
        self._fire: NDArray[np.int16] = np.zeros((0, 0), dtype=np.int16)
        self._row_idx: NDArray[np.intp] = np.zeros((0, 0), dtype=np.intp)
        self._col_idx: NDArray[np.intp] = np.zeros((0, 0), dtype=np.intp)
        self._decay: NDArray[np.int16] = np.zeros((0, 0), dtype=np.int16)
        self._wind: NDArray[np.int16] = np.zeros((0, 0), dtype=np.int16)
        self._src_col: NDArray[np.intp] = np.zeros((0, 0), dtype=np.intp)
        self._step_accum: float = 0.0
        self._ensure_size(width, height)

    def _ensure_size(self, width: int, plot_height: int) -> None:
        self._canvas.resize(width, plot_height)
        sub_h = self._canvas.sub_height
        if self._fire.shape != (sub_h, width):
            self._fire = np.zeros((sub_h, width), dtype=np.int16)
            if sub_h > 1:
                self._row_idx = np.arange(sub_h - 1, dtype=np.intp)[:, None]
                self._col_idx = np.arange(width, dtype=np.intp)[None, :]
                self._decay = np.zeros((sub_h - 1, width), dtype=np.int16)
                self._wind = np.zeros((sub_h - 1, width), dtype=np.int16)
                self._src_col = np.zeros((sub_h - 1, width), dtype=np.intp)
            else:
                self._row_idx = np.zeros((0, 0), dtype=np.intp)
                self._col_idx = np.zeros((0, 0), dtype=np.intp)
                self._decay = np.zeros((0, 0), dtype=np.int16)
                self._wind = np.zeros((0, 0), dtype=np.int16)
                self._src_col = np.zeros((0, 0), dtype=np.intp)

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
        *,
        lut: ThemeLUT,
        beat_intensity: float = 0.0,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        step: bool = True,
    ) -> None:
        """Seed bottom fire row from FFT bins, propagate upward, and blit half-blocks."""
        plot_height = max(1, grid.height - row_offset)
        self._ensure_size(grid.width, plot_height)
        sub_h, w = self._fire.shape

        n_steps = 0
        if step and sub_h >= 2 and w >= 1:
            self._step_accum += min(4.0, max(0.0, float(dt) * 60.0))
            n_steps = int(self._step_accum)
            self._step_accum -= n_steps

        if n_steps > 0:
            n = min(w, len(bins))
            if n > 0:
                bin_arr = np.asarray(bins[:n], dtype=np.float32)
                boost = 1.0 + 0.35 * min(1.0, max(0.0, beat_intensity))
                seeded = np.clip(
                    np.rint(bin_arr * boost * (PALETTE_SIZE - 1)),
                    0,
                    PALETTE_SIZE - 1,
                ).astype(np.int16)
                self._fire[-1, :n] = seeded
                if n < w:
                    self._fire[-1, n:] = 0

            for _ in range(n_steps):
                decay = self._rng.integers(0, 4, size=(sub_h - 1, w), dtype=np.int16)
                wind = self._rng.integers(-1, 2, size=(sub_h - 1, w), dtype=np.int16)
                np.add(self._col_idx, wind, out=self._src_col)
                np.clip(self._src_col, 0, w - 1, out=self._src_col)
                np.subtract(
                    self._fire[1:, :][self._row_idx, self._src_col],
                    decay,
                    out=self._fire[:-1, :],
                )
                np.maximum(0, self._fire[:-1, :], out=self._fire[:-1, :])

        np.copyto(self._canvas._pixels, self._fire)
        self._canvas._pixels[self._fire <= 1] = BG_DEFAULT
        np.minimum(PALETTE_SIZE - 1, self._canvas._pixels, out=self._canvas._pixels)
        self._canvas.blit_to(grid, row_offset=row_offset)
