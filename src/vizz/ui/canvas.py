"""Vectorized Braille (2x4) and Half-Block (1x2) terminal canvases."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vizz.ui.renderer import CellGrid
from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT

# Braille dot bitmasks for (dx in {0, 1}, dy in {0, 1, 2, 3} top-to-bottom)
_BRAILLE_BITS = (
    (0x01, 0x02, 0x04, 0x40),
    (0x08, 0x10, 0x20, 0x80),
)
_BRAILLE_CHARS: NDArray[np.str_] = np.array(
    [chr(0x2800 + i) for i in range(256)],
    dtype="U1",
)
_BIT_LUT = np.array(_BRAILLE_BITS, dtype=np.uint8)


class BrailleCanvas:
    """2x4 sub-pixel canvas per terminal cell using Unicode Braille (U+2800..U+28FF)."""

    _t_cache: dict[int, NDArray[np.float32]] = {}
    _line_cap: int = 0
    _f32_xs: NDArray[np.float32] = np.empty(0, dtype=np.float32)
    _f32_ys: NDArray[np.float32] = np.empty(0, dtype=np.float32)
    _xs_flat: NDArray[np.intp] = np.empty(0, dtype=np.intp)
    _ys_flat: NDArray[np.intp] = np.empty(0, dtype=np.intp)
    _valid_flat: NDArray[np.bool_] = np.empty(0, dtype=np.bool_)
    _tmp_bool: NDArray[np.bool_] = np.empty(0, dtype=np.bool_)

    def __init__(self, width: int, height: int) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.sub_width = self.width * 2
        self.sub_height = self.height * 4
        self._masks: NDArray[np.uint8] = np.zeros((self.height, self.width), dtype=np.uint8)
        self._fg: NDArray[np.int16] = np.full((self.height, self.width), FG_DEFAULT, dtype=np.int16)

    @classmethod
    def _ensure_line_bufs(cls, total: int) -> None:
        if total <= cls._line_cap:
            return
        cap = max(total, max(4096, cls._line_cap * 2))
        cls._line_cap = cap
        cls._f32_xs = np.empty(cap, dtype=np.float32)
        cls._f32_ys = np.empty(cap, dtype=np.float32)
        cls._xs_flat = np.empty(cap, dtype=np.intp)
        cls._ys_flat = np.empty(cap, dtype=np.intp)
        cls._valid_flat = np.empty(cap, dtype=np.bool_)
        cls._tmp_bool = np.empty(cap, dtype=np.bool_)

    def resize(self, width: int, height: int) -> None:
        """Resize canvas buffers if dimensions changed."""
        width = max(1, width)
        height = max(1, height)
        if width == self.width and height == self.height:
            return
        self.width = width
        self.height = height
        self.sub_width = width * 2
        self.sub_height = height * 4
        self._masks = np.zeros((height, width), dtype=np.uint8)
        self._fg = np.full((height, width), FG_DEFAULT, dtype=np.int16)

    def clear(self) -> None:
        """Clear all sub-pixel dots."""
        self._masks.fill(0)
        self._fg.fill(FG_DEFAULT)

    def set_pixel(self, sx: int, sy: int, fg_idx: int) -> None:
        """Set a sub-pixel dot at ``(sx, sy)`` with bounds clamping."""
        if 0 <= sx < self.sub_width and 0 <= sy < self.sub_height:
            col = sx >> 1
            row = sy >> 2
            self._masks[row, col] |= _BRAILLE_BITS[sx & 1][sy & 3]
            self._fg[row, col] = fg_idx

    def draw_line(self, x0: int, y0: int, x1: int, y1: int, fg_idx: int) -> None:
        """Draw a continuous sub-pixel line using Bresenham's algorithm."""
        sub_w = self.sub_width
        sub_h = self.sub_height
        if (
            (x0 < 0 and x1 < 0)
            or (x0 >= sub_w and x1 >= sub_w)
            or (y0 < 0 and y1 < 0)
            or (y0 >= sub_h and y1 >= sub_h)
        ):
            return

        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy

        masks = self._masks
        fg = self._fg
        bits = _BRAILLE_BITS

        while True:
            if 0 <= x0 < sub_w and 0 <= y0 < sub_h:
                col = x0 >> 1
                row = y0 >> 2
                masks[row, col] |= bits[x0 & 1][y0 & 3]
                fg[row, col] = fg_idx
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def draw_lines(
        self,
        x0: NDArray[np.int32],
        y0: NDArray[np.int32],
        x1: NDArray[np.int32],
        y1: NDArray[np.int32],
        fg_idx: NDArray[np.int16] | int,
    ) -> None:
        """Vectorized batched line rasterizer for M segments in pure NumPy."""
        m = int(x0.shape[0])
        if m == 0:
            return

        sub_w = self.sub_width
        sub_h = self.sub_height
        on_screen = ~(
            ((x0 < 0) & (x1 < 0))
            | ((x0 >= sub_w) & (x1 >= sub_w))
            | ((y0 < 0) & (y1 < 0))
            | ((y0 >= sub_h) & (y1 >= sub_h))
        )
        if not np.any(on_screen):
            return

        sx0 = x0[on_screen]
        sy0 = y0[on_screen]
        sx1 = x1[on_screen]
        sy1 = y1[on_screen]

        dx = sx1 - sx0
        dy = sy1 - sy0
        max_span = int(max(np.max(np.abs(dx)), np.max(np.abs(dy))))
        steps = min(max(1, max_span), max(sub_w, sub_h))
        s_pts = steps + 1
        m_on = int(sx0.shape[0])
        total = m_on * s_pts

        t = self._t_cache.get(steps)
        if t is None:
            t = np.linspace(0.0, 1.0, s_pts, dtype=np.float32)[None, :]
            self._t_cache[steps] = t

        self._ensure_line_bufs(total)
        fxs = self._f32_xs[:total].reshape(m_on, s_pts)
        fys = self._f32_ys[:total].reshape(m_on, s_pts)
        xs = self._xs_flat[:total].reshape(m_on, s_pts)
        ys = self._ys_flat[:total].reshape(m_on, s_pts)
        valid = self._valid_flat[:total].reshape(m_on, s_pts)
        tmp_b = self._tmp_bool[:total].reshape(m_on, s_pts)

        np.multiply(dx[:, None].astype(np.float32), t, out=fxs)
        fxs += sx0[:, None].astype(np.float32)
        np.rint(fxs, out=fxs)
        np.copyto(xs, fxs, casting="unsafe")

        np.multiply(dy[:, None].astype(np.float32), t, out=fys)
        fys += sy0[:, None].astype(np.float32)
        np.rint(fys, out=fys)
        np.copyto(ys, fys, casting="unsafe")

        np.greater_equal(xs, 0, out=valid)
        np.less(xs, sub_w, out=tmp_b)
        valid &= tmp_b
        np.greater_equal(ys, 0, out=tmp_b)
        valid &= tmp_b
        np.less(ys, sub_h, out=tmp_b)
        valid &= tmp_b

        if not np.any(valid):
            return

        vx = xs[valid]
        vy = ys[valid]
        flat_cells = (vy >> 2) * self.width + (vx >> 1)
        np.bitwise_or.at(self._masks.ravel(), flat_cells, _BIT_LUT[vx & 1, vy & 3])
        if isinstance(fg_idx, int):
            self._fg.ravel()[flat_cells] = fg_idx
        else:
            s_fg = fg_idx[on_screen]
            vfg = np.broadcast_to(s_fg[:, None], xs.shape)[valid]
            self._fg.ravel()[flat_cells] = vfg

    def blit_to(self, grid: CellGrid, row_offset: int = 0) -> None:
        """Write rendered Braille cells into ``grid`` in vectorized NumPy."""
        max_r = min(self.height, grid.height - row_offset)
        max_c = min(self.width, grid.width)
        if max_r <= 0 or max_c <= 0:
            return

        masks = self._masks[:max_r, :max_c]
        nz = masks != 0
        if not np.any(nz):
            return

        dest_chars = grid.chars[row_offset : row_offset + max_r, :max_c]
        dest_fg = grid.fg[row_offset : row_offset + max_r, :max_c]
        dest_bg = grid.bg[row_offset : row_offset + max_r, :max_c]

        dest_chars[nz] = _BRAILLE_CHARS[masks[nz]]
        dest_fg[nz] = self._fg[:max_r, :max_c][nz]
        dest_bg[nz] = BG_DEFAULT


class HalfBlockCanvas:
    """1x2 vertical sub-pixel canvas using Unicode half-blocks (▀ / ▄ / █)."""

    def __init__(self, width: int, height: int) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.sub_height = self.height * 2
        self._pixels: NDArray[np.int16] = np.full(
            (self.sub_height, self.width),
            BG_DEFAULT,
            dtype=np.int16,
        )

    def resize(self, width: int, height: int) -> None:
        """Resize pixel storage if dimensions changed."""
        width = max(1, width)
        height = max(1, height)
        if width == self.width and height == self.height:
            return
        self.width = width
        self.height = height
        self.sub_height = height * 2
        self._pixels = np.full((self.sub_height, width), BG_DEFAULT, dtype=np.int16)

    def clear(self) -> None:
        """Reset all sub-pixels to transparent/default background."""
        self._pixels.fill(BG_DEFAULT)

    def scroll_left(self, cols: int = 1) -> None:
        """Shift existing columns left by ``cols``."""
        if cols <= 0 or cols >= self.width:
            if cols >= self.width:
                self.clear()
            return
        self._pixels[:, :-cols] = self._pixels[:, cols:]
        self._pixels[:, -cols:] = BG_DEFAULT

    def set_pixel(self, x: int, sy: int, color_idx: int) -> None:
        """Set a sub-pixel color index at ``(x, sy)`` with bounds checking."""
        if 0 <= x < self.width and 0 <= sy < self.sub_height:
            self._pixels[sy, x] = color_idx

    def blit_to(self, grid: CellGrid, row_offset: int = 0) -> None:
        """Encode vertical sub-pixel pairs into half-block cells in vectorized NumPy."""
        max_r = min(self.height, grid.height - row_offset)
        max_c = min(self.width, grid.width)
        if max_r <= 0 or max_c <= 0:
            return

        top = self._pixels[0 : 2 * max_r : 2, :max_c]
        bot = self._pixels[1 : 2 * max_r : 2, :max_c]

        has_top = top >= 0
        has_bot = bot >= 0
        both = has_top & has_bot
        same = both & (top == bot)
        diff = both & (top != bot)
        only_top = has_top & (~has_bot)
        only_bot = (~has_top) & has_bot

        dest_chars = grid.chars[row_offset : row_offset + max_r, :max_c]
        dest_fg = grid.fg[row_offset : row_offset + max_r, :max_c]
        dest_bg = grid.bg[row_offset : row_offset + max_r, :max_c]

        if np.any(same):
            dest_chars[same] = "█"
            dest_fg[same] = top[same]
            dest_bg[same] = BG_DEFAULT
        if np.any(diff):
            dest_chars[diff] = "▀"
            dest_fg[diff] = top[diff]
            dest_bg[diff] = bot[diff]
        if np.any(only_top):
            dest_chars[only_top] = "▀"
            dest_fg[only_top] = top[only_top]
            dest_bg[only_top] = BG_DEFAULT
        if np.any(only_bot):
            dest_chars[only_bot] = "▄"
            dest_fg[only_bot] = bot[only_bot]
            dest_bg[only_bot] = BG_DEFAULT
