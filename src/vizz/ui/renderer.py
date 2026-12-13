"""Vectorized differential cell-grid frame renderer with SGR state tracking."""

from __future__ import annotations

import sys
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT, RGB_INDEX_BASE, ThemeLUT

SGR_RESET = "\x1b[0m"
SYNC_START = "\x1b[?2026h"
SYNC_END = "\x1b[?2026l"
CURSOR_GAP_THRESHOLD = 4


class CellGrid:
    """Pre-allocated 2D terminal cell buffer storing char ('U1'), fg_idx, and bg_idx."""

    def __init__(self, width: int, height: int) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.chars: NDArray[np.str_] = np.full((self.height, self.width), " ", dtype="U1")
        self.fg: NDArray[np.int16] = np.full((self.height, self.width), FG_DEFAULT, dtype=np.int16)
        self.bg: NDArray[np.int16] = np.full((self.height, self.width), BG_DEFAULT, dtype=np.int16)

    def resize(self, width: int, height: int) -> None:
        """Resize cell storage if terminal dimensions changed."""
        width = max(1, width)
        height = max(1, height)
        if width == self.width and height == self.height:
            return
        self.width = width
        self.height = height
        self.chars = np.full((height, width), " ", dtype="U1")
        self.fg = np.full((height, width), FG_DEFAULT, dtype=np.int16)
        self.bg = np.full((height, width), BG_DEFAULT, dtype=np.int16)

    def clear(self) -> None:
        """Reset all cells to blank space with default colors."""
        self.chars.fill(" ")
        self.fg.fill(FG_DEFAULT)
        self.bg.fill(BG_DEFAULT)

    def set_text(
        self,
        row: int,
        col: int,
        text: str,
        fg_idx: int = FG_DEFAULT,
        bg_idx: int = BG_DEFAULT,
    ) -> None:
        """Write clipped text into a row starting at ``col``."""
        if row < 0 or row >= self.height or col >= self.width:
            return
        start = max(0, col)
        offset = start - col
        limit = min(len(text) - offset, self.width - start)
        if limit <= 0:
            return
        row_chars = self.chars[row]
        row_fg = self.fg[row]
        row_bg = self.bg[row]
        for i in range(limit):
            c = start + i
            row_chars[c] = text[offset + i]
            row_fg[c] = fg_idx
            row_bg[c] = bg_idx


class FrameRenderer:
    """Emits minimal differential ANSI updates in a single stdout.buffer.write call."""

    def __init__(self, stream: BinaryIO | None = None) -> None:
        self._stream: BinaryIO = stream if stream is not None else sys.stdout.buffer
        self._prev_chars: NDArray[np.str_] | None = None
        self._prev_fg: NDArray[np.int16] | None = None
        self._prev_bg: NDArray[np.int16] | None = None
        self._dirty_mask: NDArray[np.bool_] | None = None
        self._tmp_mask: NDArray[np.bool_] | None = None
        self._prev_palette_version: int = -1

    def invalidate(self) -> None:
        """Force a full-frame repaint on the next render (e.g. resize or mode switch)."""
        self._prev_chars = None
        self._prev_fg = None
        self._prev_bg = None

    def render(self, grid: CellGrid, lut: ThemeLUT) -> bytes:
        """Diff ``grid`` against previous frame in NumPy, emit minimal ANSI runs, write once."""
        h, w = grid.height, grid.width
        full_redraw = (
            self._prev_chars is None
            or self._prev_fg is None
            or self._prev_bg is None
            or self._prev_fg.shape != (h, w)
        )

        if full_redraw:
            self._prev_chars = grid.chars.copy()
            self._prev_fg = grid.fg.copy()
            self._prev_bg = grid.bg.copy()
            self._dirty_mask = np.ones((h, w), dtype=np.bool_)
            self._tmp_mask = np.zeros((h, w), dtype=np.bool_)
            dirty_rows = np.arange(h, dtype=np.intp)
        else:
            assert self._dirty_mask is not None
            assert self._tmp_mask is not None
            np.not_equal(grid.chars, self._prev_chars, out=self._dirty_mask)
            np.not_equal(grid.fg, self._prev_fg, out=self._tmp_mask)
            self._dirty_mask |= self._tmp_mask
            np.not_equal(grid.bg, self._prev_bg, out=self._tmp_mask)
            self._dirty_mask |= self._tmp_mask
            if lut.palette_version != self._prev_palette_version:
                np.greater_equal(grid.fg, 0, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask
                np.greater_equal(grid.bg, 0, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask
                np.greater_equal(self._prev_fg, 0, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask
                np.greater_equal(self._prev_bg, 0, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask
            dirty_rows = np.flatnonzero(np.any(self._dirty_mask, axis=1))
            if dirty_rows.size == 0:
                return b""

        out: list[str] = [SYNC_START]
        fg_default_seq = "\x1b[39m"
        bg_default_seq = "\x1b[49m"
        cur_fg_seq = fg_default_seq
        cur_bg_seq = bg_default_seq
        cur_fg_idx = -1
        cur_bg_idx = -1
        cursor_r = -1
        cursor_c = -1

        if full_redraw:
            out.append(SGR_RESET)

        chars_list = grid.chars.tolist()
        fg_list = grid.fg.tolist()
        bg_list = grid.bg.tolist()
        palette_fg = lut.palette_fg
        palette_bg = lut.palette_bg
        rgb_fg_table = lut.rgb_fg_table
        palette_fg_len = len(palette_fg)
        palette_bg_len = len(palette_bg)
        rgb_len = len(rgb_fg_table)
        dirty_mask = self._dirty_mask
        assert dirty_mask is not None

        for r_idx in dirty_rows:
            r = int(r_idx)
            row_chars = chars_list[r]
            row_fg = fg_list[r]
            row_bg = bg_list[r]
            cols = range(w) if full_redraw else np.flatnonzero(dirty_mask[r]).tolist()

            for c in cols:
                gap = c - cursor_c
                if cursor_r == r and 0 < gap <= CURSOR_GAP_THRESHOLD:
                    # Emit intervening unchanged cells when cheaper than a cursor-jump escape
                    for k in range(cursor_c, c):
                        fg_k = row_fg[k]
                        if fg_k != cur_fg_idx:
                            cur_fg_idx = fg_k
                            if 0 <= fg_k < palette_fg_len:
                                fg_seq = palette_fg[fg_k]
                            elif fg_k >= RGB_INDEX_BASE:
                                q_idx = fg_k - RGB_INDEX_BASE
                                fg_seq = rgb_fg_table[q_idx] if q_idx < rgb_len else fg_default_seq
                            else:
                                fg_seq = fg_default_seq
                            if fg_seq != cur_fg_seq:
                                out.append(fg_seq)
                                cur_fg_seq = fg_seq

                        bg_k = row_bg[k]
                        if bg_k != cur_bg_idx:
                            cur_bg_idx = bg_k
                            bg_seq = (
                                palette_bg[bg_k] if 0 <= bg_k < palette_bg_len else bg_default_seq
                            )
                            if bg_seq != cur_bg_seq:
                                out.append(bg_seq)
                                cur_bg_seq = bg_seq

                        out.append(row_chars[k])
                    cursor_c = c
                elif cursor_r != r or cursor_c != c:
                    out.append(f"\x1b[{r + 1};{c + 1}H")
                    cursor_r = r
                    cursor_c = c

                fg_idx = row_fg[c]
                if fg_idx != cur_fg_idx:
                    cur_fg_idx = fg_idx
                    if 0 <= fg_idx < palette_fg_len:
                        fg_seq = palette_fg[fg_idx]
                    elif fg_idx >= RGB_INDEX_BASE:
                        q_idx = fg_idx - RGB_INDEX_BASE
                        fg_seq = rgb_fg_table[q_idx] if q_idx < rgb_len else fg_default_seq
                    else:
                        fg_seq = fg_default_seq
                    if fg_seq != cur_fg_seq:
                        out.append(fg_seq)
                        cur_fg_seq = fg_seq

                bg_idx = row_bg[c]
                if bg_idx != cur_bg_idx:
                    cur_bg_idx = bg_idx
                    bg_seq = palette_bg[bg_idx] if 0 <= bg_idx < palette_bg_len else bg_default_seq
                    if bg_seq != cur_bg_seq:
                        out.append(bg_seq)
                        cur_bg_seq = bg_seq

                out.append(row_chars[c])
                cursor_c += 1

        if cur_fg_seq != fg_default_seq or cur_bg_seq != bg_default_seq:
            out.append(SGR_RESET)
        out.append(SYNC_END)

        payload = "".join(out).encode("utf-8")
        self._stream.write(payload)
        self._stream.flush()

        if not full_redraw:
            np.copyto(self._prev_chars, grid.chars)  # type: ignore[arg-type]
            np.copyto(self._prev_fg, grid.fg)  # type: ignore[arg-type]
            np.copyto(self._prev_bg, grid.bg)  # type: ignore[arg-type]
        self._prev_palette_version = lut.palette_version

        return payload
