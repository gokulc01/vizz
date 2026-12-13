"""Stereo Mirror Spectrum view: Left-up / Right-down center-split bars."""

from __future__ import annotations

from numpy.typing import NDArray

from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import BG_DEFAULT, FG_PEAK, ThemeLUT

BLOCKS = " ▁▂▃▄▅▆▇█"


class MirrorSpectrumView:
    """Renders stereo (num_bins, 2) spectrum split around the vertical center."""

    def render(
        self,
        grid: CellGrid,
        stereo_bins: NDArray[object],
        stereo_peaks: NDArray[object] | None,
        *,
        lut: ThemeLUT,
        row_offset: int = 0,
    ) -> None:
        """Draw Left channel upward and Right channel downward from the center."""
        plot_height = max(1, grid.height - row_offset)
        num_bins = min(grid.width, len(stereo_bins))
        top_height = max(1, plot_height // 2)
        bot_height = max(1, plot_height - top_height)

        left_eighths = [
            int(round(min(1.0, max(0.0, float(stereo_bins[x][0]))) * (top_height * 8)))
            for x in range(num_bins)
        ]
        right_eighths = [
            int(round(min(1.0, max(0.0, float(stereo_bins[x][1]))) * (bot_height * 8)))
            for x in range(num_bins)
        ]

        left_peaks: list[int] | None = None
        right_peaks: list[int] | None = None
        if stereo_peaks is not None and len(stereo_peaks) >= num_bins:
            left_peaks = [
                min(top_height - 1, max(0, int(float(stereo_peaks[x][0]) * (top_height - 1))))
                if float(stereo_peaks[x][0]) > 0.02
                else -1
                for x in range(num_bins)
            ]
            right_peaks = [
                min(bot_height - 1, max(0, int(float(stereo_peaks[x][1]) * (bot_height - 1))))
                if float(stereo_peaks[x][1]) > 0.02
                else -1
                for x in range(num_bins)
            ]

        # Top half: Left channel growing upward from center
        for row in range(top_height):
            dest_r = row_offset + (top_height - 1 - row)
            row_base = row * 8
            fg_idx = lut.quantize_level(row / max(1, top_height - 1))
            row_chars = grid.chars[dest_r]
            row_fg = grid.fg[dest_r]
            row_bg = grid.bg[dest_r]

            for x in range(num_bins):
                fill = left_eighths[x] - row_base
                if fill >= 8:
                    row_chars[x] = BLOCKS[8]
                    row_fg[x] = fg_idx
                    row_bg[x] = BG_DEFAULT
                elif fill > 0:
                    row_chars[x] = BLOCKS[fill]
                    row_fg[x] = fg_idx
                    row_bg[x] = BG_DEFAULT
                elif left_peaks is not None and left_peaks[x] == row:
                    row_chars[x] = "─"
                    row_fg[x] = FG_PEAK
                    row_bg[x] = BG_DEFAULT

        # Bottom half: Right channel growing downward from center
        if plot_height >= 2:
            for row in range(bot_height):
                dest_r = row_offset + top_height + row
                row_base = row * 8
                fg_idx = lut.quantize_level(row / max(1, bot_height - 1))
                row_chars = grid.chars[dest_r]
                row_fg = grid.fg[dest_r]
                row_bg = grid.bg[dest_r]

                for x in range(num_bins):
                    fill = right_eighths[x] - row_base
                    if fill >= 8:
                        row_chars[x] = "█"
                        row_fg[x] = fg_idx
                        row_bg[x] = BG_DEFAULT
                    elif fill >= 4:
                        row_chars[x] = "▀"
                        row_fg[x] = fg_idx
                        row_bg[x] = BG_DEFAULT
                    elif fill > 0:
                        row_chars[x] = "▔"
                        row_fg[x] = fg_idx
                        row_bg[x] = BG_DEFAULT
                    elif right_peaks is not None and right_peaks[x] == row:
                        row_chars[x] = "─"
                        row_fg[x] = FG_PEAK
                        row_bg[x] = BG_DEFAULT
