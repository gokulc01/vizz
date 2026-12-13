"""Zero-crossing stabilized oscilloscope waveform view using 2x4 Braille canvas."""

from __future__ import annotations

from numpy.typing import NDArray

from visualizer.ui.canvas import BrailleCanvas
from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import ThemeLUT


class WaveformView:
    """Renders stabilized [-1.0, 1.0] waveform samples with 2x4 Braille sub-pixels."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._canvas = BrailleCanvas(width, height)

    def render(
        self,
        grid: CellGrid,
        samples: NDArray[object],
        *,
        lut: ThemeLUT,
        row_offset: int = 0,
    ) -> None:
        """Draw stabilized waveform trace into ``grid``."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        n = len(samples)

        if n > 0 and sub_h > 0:
            prev_y: int | None = None
            for sx in range(sub_w):
                idx = min(n - 1, int(sx * n / sub_w))
                val = min(1.0, max(-1.0, float(samples[idx])))
                sy = int(round((1.0 - val) * 0.5 * (sub_h - 1)))
                sy = min(sub_h - 1, max(0, sy))

                fg_idx = lut.quantize_level(0.35 + 0.65 * abs(val))
                if prev_y is not None:
                    self._canvas.draw_line(sx - 1, prev_y, sx, sy, fg_idx)
                else:
                    self._canvas.set_pixel(sx, sy, fg_idx)
                prev_y = sy

        self._canvas.blit_to(grid, row_offset=row_offset)
