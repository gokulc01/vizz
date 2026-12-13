"""Stereo Vectorscope / Lissajous view using vectorized 2x4 Unicode Braille canvas."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from visualizer.ui.canvas import BrailleCanvas
from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import PALETTE_SIZE, ThemeLUT


class VectorscopeView:
    """Plots stereo (Left vs Right) samples on a 2x4 Braille Lissajous canvas."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._canvas = BrailleCanvas(width, height)

    def render(
        self,
        grid: CellGrid,
        stereo_points: NDArray[object],
        *,
        lut: ThemeLUT,
        row_offset: int = 0,
    ) -> None:
        """Draw stereo L/R Lissajous trace into ``grid``."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        pts = np.asarray(stereo_points, dtype=np.float32)
        n = pts.shape[0] if pts.ndim == 2 else 0
        if n > 1 and sub_w > 1 and sub_h > 1:
            half_w = np.float32((sub_w - 1) * 0.5)
            half_h = np.float32((sub_h - 1) * 0.5)
            left = np.clip(pts[:, 0], -1.0, 1.0)
            right = np.clip(pts[:, 1], -1.0, 1.0)
            sx = np.rint((left + np.float32(1.0)) * half_w).astype(np.int32)
            sy = np.rint((np.float32(1.0) - right) * half_h).astype(np.int32)
            amp = np.clip(np.hypot(left, right) * np.float32(0.7071), 0.0, 1.0)
            fg = np.clip(
                np.rint((np.float32(0.25) + np.float32(0.75) * amp[1:]) * (PALETTE_SIZE - 1)),
                0,
                PALETTE_SIZE - 1,
            ).astype(np.int16)
            self._canvas.draw_lines(sx[:-1], sy[:-1], sx[1:], sy[1:], fg)

        self._canvas.blit_to(grid, row_offset=row_offset)
