"""Radial / Polar Spectrum visualization mode on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from visualizer.ui.canvas import BrailleCanvas
from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import FG_PEAK, PALETTE_SIZE, ThemeLUT

NUM_SPOKES = 72


class RadialSpectrumView:
    """Aspect-ratio-corrected circular FFT ring with mirrored radial spokes & peak tips."""

    def __init__(self, width: int = 80, height: int = 24, *, num_spokes: int = NUM_SPOKES) -> None:
        self._n = max(16, num_spokes - (num_spokes % 2))
        self._half = self._n // 2
        self._canvas = BrailleCanvas(width, height)

        self._theta_base: NDArray[np.float32] = np.linspace(
            -math.pi * 0.5,
            1.5 * math.pi,
            self._n,
            endpoint=False,
            dtype=np.float32,
        )
        self._spoke_vals: NDArray[np.float32] = np.zeros(self._n, dtype=np.float32)
        self._peaks: NDArray[np.float32] = np.zeros(self._n, dtype=np.float32)
        self._angles: NDArray[np.float32] = np.zeros(self._n, dtype=np.float32)
        self._cos_a: NDArray[np.float32] = np.zeros(self._n, dtype=np.float32)
        self._sin_a: NDArray[np.float32] = np.zeros(self._n, dtype=np.float32)
        self._x0: NDArray[np.int32] = np.zeros(self._n, dtype=np.int32)
        self._y0: NDArray[np.int32] = np.zeros(self._n, dtype=np.int32)
        self._x1: NDArray[np.int32] = np.zeros(self._n, dtype=np.int32)
        self._y1: NDArray[np.int32] = np.zeros(self._n, dtype=np.int32)
        self._px: NDArray[np.int32] = np.zeros(self._n, dtype=np.int32)
        self._py: NDArray[np.int32] = np.zeros(self._n, dtype=np.int32)
        self._bin_sample_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)

        self._rot = 0.0
        self._breath = 0.0

    @property
    def spoke_lengths(self) -> NDArray[np.float32]:
        """Expose current normalized spoke lengths for testing."""
        return self._spoke_vals

    @property
    def peak_lengths(self) -> NDArray[np.float32]:
        """Expose current peak-hold spoke lengths for testing."""
        return self._peaks

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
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
        """Compute mirrored radial spokes, peak-hold dots, and draw onto BrailleCanvas."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 8 or sub_h < 8:
            return

        dt_safe = min(0.05, max(1e-4, dt))
        bass_c = min(1.0, max(0.0, bass))
        mid_c = min(1.0, max(0.0, mid))
        treble_c = min(1.0, max(0.0, treble))
        beat_c = min(1.0, max(0.0, beat_intensity))

        if animate:
            self._rot += dt_safe * (0.22 + 0.65 * mid_c) + (0.08 if beat_triggered else 0.0)
            self._breath += dt_safe * 2.0

        # Sample log-binned FFT symmetrically onto left & right halves
        num_bins = len(bins)
        if num_bins > 0:
            if self._bin_sample_idx.shape[0] != self._half or (
                num_bins > 1 and self._bin_sample_idx[-1] >= num_bins
            ):
                self._bin_sample_idx = np.linspace(
                    0,
                    max(0, num_bins - 1),
                    self._half,
                    dtype=np.intp,
                )
            half_vals = np.clip(
                np.asarray(bins, dtype=np.float32)[self._bin_sample_idx],
                0.0,
                1.0,
            )
            self._spoke_vals[: self._half] = half_vals
            self._spoke_vals[self._half :] = half_vals[::-1]
        else:
            self._spoke_vals.fill(0.0)

        frame_scale = min(max(dt_safe * 60.0, 0.1), 4.0)
        self._peaks *= np.float32(0.88 ** frame_scale)
        np.maximum(self._peaks, self._spoke_vals, out=self._peaks)

        cx = sub_w * 0.5
        cy = sub_h * 0.5
        max_r = max(4.0, min(sub_w, sub_h) * 0.45)
        base_r = max_r * (0.32 + 0.08 * bass_c + 0.06 * beat_c + 0.015 * math.sin(self._breath))
        span_r = max(1.0, max_r - base_r)

        np.add(self._theta_base, np.float32(self._rot), out=self._angles)
        np.cos(self._angles, out=self._cos_a)
        np.sin(self._angles, out=self._sin_a)

        r_inner = base_r - self._spoke_vals * np.float32(span_r * 0.18)
        r_outer = base_r + self._spoke_vals * np.float32(span_r)
        r_peak = base_r + self._peaks * np.float32(span_r) + np.float32(1.0)

        self._x0[:] = np.clip(np.rint(cx + self._cos_a * r_inner).astype(np.int32), 0, sub_w - 1)
        self._y0[:] = np.clip(np.rint(cy + self._sin_a * r_inner).astype(np.int32), 0, sub_h - 1)
        self._x1[:] = np.clip(np.rint(cx + self._cos_a * r_outer).astype(np.int32), 0, sub_w - 1)
        self._y1[:] = np.clip(np.rint(cy + self._sin_a * r_outer).astype(np.int32), 0, sub_h - 1)
        self._px[:] = np.clip(np.rint(cx + self._cos_a * r_peak).astype(np.int32), 0, sub_w - 1)
        self._py[:] = np.clip(np.rint(cy + self._sin_a * r_peak).astype(np.int32), 0, sub_h - 1)

        # Draw inner core ring (batched)
        core_r = np.float32(base_r * 0.55)
        core_fg = lut.quantize_level(0.22 + 0.35 * bass_c)
        cx_arr = np.rint(cx + self._cos_a * core_r).astype(np.int32)
        cy_arr = np.rint(cy + self._sin_a * core_r).astype(np.int32)
        self._canvas.draw_lines(cx_arr, cy_arr, np.roll(cx_arr, -1), np.roll(cy_arr, -1), core_fg)

        # Draw radial spokes (batched) & peak-hold dots
        spoke_fg = np.clip(
            np.rint(
                np.clip(0.25 + 0.65 * self._spoke_vals + 0.20 * treble_c, 0.0, 1.0)
                * (PALETTE_SIZE - 1)
            ),
            0,
            PALETTE_SIZE - 1,
        ).astype(np.int16)
        self._canvas.draw_lines(self._x0, self._y0, self._x1, self._y1, spoke_fg)

        peak_mask = self._peaks > 0.03
        if np.any(peak_mask):
            for px_i, py_i in zip(self._px[peak_mask], self._py[peak_mask]):
                self._canvas.set_pixel(int(px_i), int(py_i), FG_PEAK)

        self._canvas.blit_to(grid, row_offset=row_offset)
