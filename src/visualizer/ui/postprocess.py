"""Global Bass-Shake + transient Chromatic Aberration post-processing pass."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from visualizer.ui.renderer import CellGrid
from visualizer.ui.themes import BG_DEFAULT, FG_DEFAULT, PALETTE_SIZE, RGB_INDEX_BASE, ThemeLUT


class FXMode(str, Enum):
    """Post-processing effect modes cycled live via 'x'."""

    OFF = "off"
    SHAKE = "shake"
    SHAKE_CHROMA = "chroma"

    def next(self) -> FXMode:
        """Cycle OFF -> SHAKE -> SHAKE_CHROMA -> OFF."""
        members = list(FXMode)
        idx = members.index(self)
        return members[(idx + 1) % len(members)]


class PostProcessor:
    """Zero-allocation post-processor applying trauma-squared shake and RGB split."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._trauma = 0.0
        self._phase = 0.0
        self._last_dx = 0
        self._last_dy = 0

        self._w = 0
        self._h = 0
        self._tmp_chars: NDArray[np.str_] = np.empty((0, 0), dtype="U1")
        self._tmp_fg: NDArray[np.int16] = np.empty((0, 0), dtype=np.int16)
        self._tmp_bg: NDArray[np.int16] = np.empty((0, 0), dtype=np.int16)
        self._safe_fg: NDArray[np.int16] = np.empty((0, 0), dtype=np.int16)
        self._rgb_buf: NDArray[np.uint8] = np.empty((0, 0, 3), dtype=np.uint8)
        self._out_rgb: NDArray[np.uint8] = np.empty((0, 0, 3), dtype=np.uint8)
        self._nz_mask: NDArray[np.bool_] = np.empty((0, 0), dtype=np.bool_)
        self._ensure_size(width, height)

    @property
    def trauma(self) -> float:
        """Current trauma level in [0.0, 1.0]."""
        return self._trauma

    @property
    def last_offset(self) -> tuple[int, int]:
        """Most recent (dx, dy) integer cell shake offset."""
        return self._last_dx, self._last_dy

    def reset(self) -> None:
        """Reset trauma and offset cleanly."""
        self._trauma = 0.0
        self._last_dx = 0
        self._last_dy = 0

    def _ensure_size(self, width: int, height: int) -> None:
        width = max(1, width)
        height = max(1, height)
        if width == self._w and height == self._h:
            return
        self._w = width
        self._h = height
        self._tmp_chars = np.empty((height, width), dtype="U1")
        self._tmp_fg = np.empty((height, width), dtype=np.int16)
        self._tmp_bg = np.empty((height, width), dtype=np.int16)
        self._safe_fg = np.empty((height, width), dtype=np.int16)
        self._rgb_buf = np.empty((height, width, 3), dtype=np.uint8)
        self._out_rgb = np.empty((height, width, 3), dtype=np.uint8)
        self._nz_mask = np.empty((height, width), dtype=np.bool_)

    def _update_trauma(
        self,
        *,
        bass: float,
        beat_triggered: bool,
        dt: float,
        bass_threshold: float = 0.65,
    ) -> tuple[int, int]:
        """Update trauma-squared physics and compute clamped (dx, dy) in [-2..2, -1..1]."""
        dt_safe = min(0.1, max(0.0, dt))
        bass_c = min(1.0, max(0.0, bass))

        if beat_triggered:
            self._trauma = min(1.0, self._trauma + 0.65)
        elif bass_c > bass_threshold:
            self._trauma = min(1.0, self._trauma + (bass_c - bass_threshold) * 1.4)

        self._trauma *= math.exp(-5.5 * dt_safe)
        if self._trauma < 0.05:
            self._trauma = 0.0
            self._last_dx = 0
            self._last_dy = 0
            return 0, 0

        self._phase += dt_safe
        shake = self._trauma * self._trauma
        raw_dx = math.sin(self._phase * 37.0) * 2.4 * shake
        raw_dy = math.cos(self._phase * 29.0) * 1.3 * shake

        dx = max(-2, min(2, int(round(raw_dx))))
        dy = max(-1, min(1, int(round(raw_dy))))
        self._last_dx = dx
        self._last_dy = dy
        return dx, dy

    def apply(
        self,
        grid: CellGrid,
        lut: ThemeLUT,
        *,
        fx_mode: FXMode,
        bass: float,
        beat_triggered: bool,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
    ) -> tuple[int, int]:
        """Apply bass shake and transient chromatic aberration to ``grid`` in-place.

        Returns the applied ``(dx, dy)`` offset. Fast-paths with zero copy/mutation
        when disabled or idle.
        """
        if fx_mode is FXMode.OFF:
            self.reset()
            return 0, 0

        dx, dy = self._update_trauma(bass=bass, beat_triggered=beat_triggered, dt=dt)
        do_chroma = fx_mode is FXMode.SHAKE_CHROMA and self._trauma > 0.55

        if dx == 0 and dy == 0 and not do_chroma:
            return 0, 0

        plot_h = grid.height - row_offset
        w = grid.width
        if plot_h <= 0 or w <= 0:
            return 0, 0

        self._ensure_size(w, plot_h)

        chars_view = grid.chars[row_offset : row_offset + plot_h, :w]
        fg_view = grid.fg[row_offset : row_offset + plot_h, :w]
        bg_view = grid.bg[row_offset : row_offset + plot_h, :w]

        # 1. Vectorized integer (dx, dy) buffer translation
        if dx != 0 or dy != 0:
            np.copyto(self._tmp_chars, chars_view)
            np.copyto(self._tmp_fg, fg_view)
            np.copyto(self._tmp_bg, bg_view)

            chars_view.fill(" ")
            fg_view.fill(FG_DEFAULT)
            bg_view.fill(BG_DEFAULT)

            sx0 = max(0, -dx)
            sx1 = min(w, w - dx)
            sy0 = max(0, -dy)
            sy1 = min(plot_h, plot_h - dy)

            dx0 = max(0, dx)
            dx1 = dx0 + (sx1 - sx0)
            dy0 = max(0, dy)
            dy1 = dy0 + (sy1 - sy0)

            if sx1 > sx0 and sy1 > sy0:
                chars_view[dy0:dy1, dx0:dx1] = self._tmp_chars[sy0:sy1, sx0:sx1]
                fg_view[dy0:dy1, dx0:dx1] = self._tmp_fg[sy0:sy1, sx0:sx1]
                bg_view[dy0:dy1, dx0:dx1] = self._tmp_bg[sy0:sy1, sx0:sx1]

        # 2. Transient-only vectorized RGB split (Red +1 col, Blue -1 col, Green anchored)
        if do_chroma and w >= 3:
            np.copyto(self._safe_fg, fg_view)
            invalid = (self._safe_fg < 0) | (self._safe_fg >= PALETTE_SIZE + 2)
            self._safe_fg[invalid] = PALETTE_SIZE + 2  # maps to (0, 0, 0)

            np.take(lut.palette_rgb_vals[:, 0], self._safe_fg, out=self._rgb_buf[:, :, 0])
            np.take(lut.palette_rgb_vals[:, 1], self._safe_fg, out=self._rgb_buf[:, :, 1])
            np.take(lut.palette_rgb_vals[:, 2], self._safe_fg, out=self._rgb_buf[:, :, 2])

            self._out_rgb.fill(0)
            # Green anchored
            np.copyto(self._out_rgb[:, :, 1], self._rgb_buf[:, :, 1])
            # Red shifted +1 col
            np.copyto(self._out_rgb[:, 1:, 0], self._rgb_buf[:, :-1, 0])
            # Blue shifted -1 col
            np.copyto(self._out_rgb[:, :-1, 2], self._rgb_buf[:, 1:, 2])

            # Borrow adjacent character into empty space cells that received R/B fringes
            empty = chars_view == " "
            red_fringe = empty[:, 1:] & (self._rgb_buf[:, :-1, 0] > 0) & (chars_view[:, :-1] != " ")
            if np.any(red_fringe):
                chars_view[:, 1:][red_fringe] = chars_view[:, :-1][red_fringe]
            empty = chars_view == " "
            blue_fringe = empty[:, :-1] & (self._rgb_buf[:, 1:, 2] > 0) & (chars_view[:, 1:] != " ")
            if np.any(blue_fringe):
                chars_view[:, :-1][blue_fringe] = chars_view[:, 1:][blue_fringe]

            np.any(self._out_rgb > 0, axis=2, out=self._nz_mask)
            if np.any(self._nz_mask):
                r_q = (self._out_rgb[:, :, 0].astype(np.int16) >> 5) << 6
                g_q = (self._out_rgb[:, :, 1].astype(np.int16) >> 5) << 3
                b_q = self._out_rgb[:, :, 2].astype(np.int16) >> 5
                quant_idx = RGB_INDEX_BASE + r_q + g_q + b_q
                fg_view[self._nz_mask] = quant_idx[self._nz_mask]

        return dx, dy
