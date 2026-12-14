"""Vectorized differential cell-grid frame renderer with SGR state tracking."""

from __future__ import annotations

import sys
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from vizz.ui.themes import BG_DEFAULT, FG_DEFAULT, RGB_INDEX_BASE, ThemeLUT

SGR_RESET = "\x1b[0m"
SGR_RESET_BYTES = b"\x1b[0m"
SYNC_START = "\x1b[?2026h"
SYNC_START_BYTES = b"\x1b[?2026h"
SYNC_END = "\x1b[?2026l"
SYNC_END_BYTES = b"\x1b[?2026l"
FG_DEFAULT_BYTES = b"\x1b[39m"
BG_DEFAULT_BYTES = b"\x1b[49m"
ERASE_EOL_BYTES = b"\x1b[K"
CURSOR_GAP_THRESHOLD = 4
_BLACK_FLOOR = 12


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

    def __init__(self, stream: BinaryIO | None = None, *, rgb_deadband: int = 16) -> None:
        self._stream: BinaryIO = stream if stream is not None else sys.stdout.buffer
        self._rgb_deadband: int = max(0, int(rgb_deadband))
        self._prev_chars: NDArray[np.str_] | None = None
        self._prev_fg: NDArray[np.int16] | None = None
        self._prev_bg: NDArray[np.int16] | None = None
        self._dirty_mask: NDArray[np.bool_] | None = None
        self._tmp_mask: NDArray[np.bool_] | None = None
        self._curr_fg_rgb: NDArray[np.uint8] | None = None
        self._curr_bg_rgb: NDArray[np.uint8] | None = None
        self._emitted_fg_rgb: NDArray[np.uint8] | None = None
        self._emitted_bg_rgb: NDArray[np.uint8] | None = None
        self._idx_scratch: NDArray[np.int16] | None = None
        self._diff_i16: NDArray[np.int16] | None = None
        self._l1_scratch: NDArray[np.int16] | None = None
        self._nonblack_curr: NDArray[np.bool_] | None = None
        self._nonblack_emit: NDArray[np.bool_] | None = None
        self._u8_scratch: NDArray[np.uint8] | None = None
        self._prev_palette_version: int = -1

        self._row_move_prefix: list[bytes] = [f"\x1b[{r + 1};".encode("ascii") for r in range(512)]
        self._col_move_suffix: list[bytes] = [f"{c + 1}H".encode("ascii") for c in range(512)]
        self._ascii_bytes: list[bytes] = [bytes((i,)) for i in range(128)]
        self._braille_bytes: list[bytes] = [chr(0x2800 + i).encode("utf-8") for i in range(256)]
        self._cp_bytes: dict[int, bytes] = {0x2580: "▀".encode()}

        self._cached_lut_id: int = -1
        self._cached_lut_version: int = -1
        self._pal_fg_bytes: list[bytes] = []
        self._pal_fg_inner: list[bytes] = []
        self._pal_bg_bytes: list[bytes] = []
        self._pal_bg_inner: list[bytes] = []
        self._pal_fg_black: list[bool] = []
        self._pal_bg_black: list[bool] = []
        self._pal_rgb: NDArray[np.uint8] = np.zeros((67, 3), dtype=np.uint8)
        self._max_fg_idx: int = RGB_INDEX_BASE + 511
        self._combined_fg_rgb: NDArray[np.uint8] = np.zeros(
            (RGB_INDEX_BASE + 513, 3), dtype=np.uint8
        )
        self._rgb_fg_bytes: list[bytes] = []
        self._rgb_fg_inner: list[bytes] = []
        self._rgb_fg_black: list[bool] = []

    def _sync_lut_tables(self, lut: ThemeLUT) -> None:
        """Refresh pre-encoded SGR bytes and RGB lookup arrays when theme/palette changes."""
        lut_id = id(lut)
        lut_ver = lut.palette_version
        if lut_id == self._cached_lut_id and lut_ver == self._cached_lut_version:
            return

        if not self._rgb_fg_bytes:
            rgb_vals = lut.rgb_fg_vals
            rgb_bytes_src = lut.rgb_fg_bytes
            needed = RGB_INDEX_BASE + len(rgb_vals) + 1
            if self._combined_fg_rgb.shape[0] < needed:
                self._combined_fg_rgb = np.zeros((needed, 3), dtype=np.uint8)
            self._max_fg_idx = RGB_INDEX_BASE + len(rgb_vals) - 1
            rgb_bytes: list[bytes] = []
            rgb_inner: list[bytes] = []
            rgb_black: list[bool] = []
            rgb_unclamped = self._combined_fg_rgb[RGB_INDEX_BASE : RGB_INDEX_BASE + len(rgb_vals)]
            rgb_unclamped[:, :] = rgb_vals
            for i in range(len(rgb_vals)):
                seq = rgb_bytes_src[i]
                rgb_bytes.append(seq)
                rgb_inner.append(seq[2:-1])
                rgb_black.append(False)
            self._rgb_fg_bytes = rgb_bytes
            self._rgb_fg_inner = rgb_inner
            self._rgb_fg_black = rgb_black

        pal_rgb_src = lut.palette_rgb_vals
        pal_fg_src = lut.palette_fg_bytes
        pal_bg_src = lut.palette_bg_bytes
        n_fg = len(pal_fg_src)
        n_bg = len(pal_bg_src)

        pal_fg_bytes: list[bytes] = []
        pal_fg_inner: list[bytes] = []
        pal_fg_black: list[bool] = []
        pal_bg_bytes: list[bytes] = []
        pal_bg_inner: list[bytes] = []
        pal_bg_black: list[bool] = []
        pal_rgb = self._pal_rgb
        pal_rgb.fill(0)

        for i in range(n_fg):
            fseq = pal_fg_src[i]
            pal_fg_bytes.append(fseq)
            pal_fg_inner.append(fseq[2:-1])
            pal_fg_black.append(False)

            if i < n_bg:
                r = int(pal_rgb_src[i, 0])
                g = int(pal_rgb_src[i, 1])
                b = int(pal_rgb_src[i, 2])
                if r < _BLACK_FLOOR and g < _BLACK_FLOOR and b < _BLACK_FLOOR:
                    pal_bg_bytes.append(BG_DEFAULT_BYTES)
                    pal_bg_inner.append(b"49")
                    pal_bg_black.append(True)
                else:
                    bseq = pal_bg_src[i]
                    pal_bg_bytes.append(bseq)
                    pal_bg_inner.append(bseq[2:-1])
                    pal_bg_black.append(False)
                    pal_rgb[i, 0] = r
                    pal_rgb[i, 1] = g
                    pal_rgb[i, 2] = b

        self._pal_fg_bytes = pal_fg_bytes
        self._pal_fg_inner = pal_fg_inner
        self._pal_fg_black = pal_fg_black
        self._pal_bg_bytes = pal_bg_bytes
        self._pal_bg_inner = pal_bg_inner
        self._pal_bg_black = pal_bg_black
        self._combined_fg_rgb[:n_fg] = pal_rgb_src[:n_fg]
        self._cached_lut_id = lut_id
        self._cached_lut_version = lut_ver

    def invalidate(self) -> None:
        """Force a full-frame repaint on the next render (e.g. resize or mode switch)."""
        self._prev_chars = None
        self._prev_fg = None
        self._prev_bg = None

    def render(self, grid: CellGrid, lut: ThemeLUT) -> bytes:
        """Diff ``grid`` against previous frame in NumPy, emit minimal ANSI runs, write once."""
        self._sync_lut_tables(lut)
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
            self._curr_fg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            self._curr_bg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            self._emitted_fg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            self._emitted_bg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            self._idx_scratch = np.zeros((h, w), dtype=np.int16)
            self._diff_i16 = np.zeros((h, w, 3), dtype=np.int16)
            self._l1_scratch = np.zeros((h, w), dtype=np.int16)
            self._nonblack_curr = np.zeros((h, w), dtype=np.bool_)
            self._nonblack_emit = np.zeros((h, w), dtype=np.bool_)
            self._u8_scratch = np.zeros((h, w), dtype=np.uint8)

        assert self._dirty_mask is not None
        assert self._tmp_mask is not None
        assert self._curr_fg_rgb is not None
        assert self._curr_bg_rgb is not None
        assert self._emitted_fg_rgb is not None
        assert self._emitted_bg_rgb is not None
        assert self._idx_scratch is not None
        assert self._diff_i16 is not None
        assert self._l1_scratch is not None
        assert self._nonblack_curr is not None
        assert self._nonblack_emit is not None
        assert self._u8_scratch is not None

        has_bg = bool(np.any(grid.bg >= 0) or np.any(self._prev_bg >= 0))
        np.clip(grid.fg, -1, self._max_fg_idx, out=self._idx_scratch)
        np.take(self._combined_fg_rgb, self._idx_scratch, axis=0, out=self._curr_fg_rgb)
        if has_bg:
            np.clip(grid.bg, -1, 65, out=self._idx_scratch)
            np.take(self._pal_rgb, self._idx_scratch, axis=0, out=self._curr_bg_rgb)

        if full_redraw:
            dirty_rows = np.arange(h, dtype=np.intp)
        else:
            np.not_equal(grid.chars, self._prev_chars, out=self._dirty_mask)
            deadband = self._rgb_deadband
            if deadband == 0:
                np.not_equal(grid.fg, self._prev_fg, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask
                if has_bg:
                    np.not_equal(grid.bg, self._prev_bg, out=self._tmp_mask)
                    self._dirty_mask |= self._tmp_mask
                if lut.palette_version != self._prev_palette_version:
                    np.greater_equal(grid.fg, 0, out=self._tmp_mask)
                    self._dirty_mask |= self._tmp_mask
                    np.greater_equal(self._prev_fg, 0, out=self._tmp_mask)
                    self._dirty_mask |= self._tmp_mask
                    if has_bg:
                        np.greater_equal(grid.bg, 0, out=self._tmp_mask)
                        self._dirty_mask |= self._tmp_mask
                        np.greater_equal(self._prev_bg, 0, out=self._tmp_mask)
                        self._dirty_mask |= self._tmp_mask
            else:
                diff = self._diff_i16
                l1 = self._l1_scratch
                u8 = self._u8_scratch
                # Foreground perceptual deadband + black-floor transition gate (no axis-2 reduce)
                np.copyto(diff, self._curr_fg_rgb)
                np.subtract(diff, self._emitted_fg_rgb, out=diff)
                np.abs(diff, out=diff)
                np.add(diff[:, :, 0], diff[:, :, 1], out=l1)
                np.add(l1, diff[:, :, 2], out=l1)
                np.greater_equal(l1, deadband, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask

                curr_fg = self._curr_fg_rgb
                emit_fg = self._emitted_fg_rgb
                np.bitwise_or(curr_fg[:, :, 0], curr_fg[:, :, 1], out=u8)
                np.bitwise_or(u8, curr_fg[:, :, 2], out=u8)
                np.not_equal(u8, 0, out=self._nonblack_curr)
                np.bitwise_or(emit_fg[:, :, 0], emit_fg[:, :, 1], out=u8)
                np.bitwise_or(u8, emit_fg[:, :, 2], out=u8)
                np.not_equal(u8, 0, out=self._nonblack_emit)
                np.not_equal(self._nonblack_curr, self._nonblack_emit, out=self._tmp_mask)
                self._dirty_mask |= self._tmp_mask

                if has_bg:
                    # Background perceptual deadband + black-floor transition gate
                    np.copyto(diff, self._curr_bg_rgb)
                    np.subtract(diff, self._emitted_bg_rgb, out=diff)
                    np.abs(diff, out=diff)
                    np.add(diff[:, :, 0], diff[:, :, 1], out=l1)
                    np.add(l1, diff[:, :, 2], out=l1)
                    np.greater_equal(l1, deadband, out=self._tmp_mask)
                    self._dirty_mask |= self._tmp_mask

                    curr_bg = self._curr_bg_rgb
                    emit_bg = self._emitted_bg_rgb
                    np.bitwise_or(curr_bg[:, :, 0], curr_bg[:, :, 1], out=u8)
                    np.bitwise_or(u8, curr_bg[:, :, 2], out=u8)
                    np.not_equal(u8, 0, out=self._nonblack_curr)
                    np.bitwise_or(emit_bg[:, :, 0], emit_bg[:, :, 1], out=u8)
                    np.bitwise_or(u8, emit_bg[:, :, 2], out=u8)
                    np.not_equal(u8, 0, out=self._nonblack_emit)
                    np.not_equal(self._nonblack_curr, self._nonblack_emit, out=self._tmp_mask)
                    self._dirty_mask |= self._tmp_mask

            dirty_rows = np.flatnonzero(np.any(self._dirty_mask, axis=1))
            if dirty_rows.size == 0:
                return b""

        out: list[bytes] = [SYNC_START_BYTES]
        append = out.append
        if full_redraw:
            append(SGR_RESET_BYTES)

        cur_fg_seq = FG_DEFAULT_BYTES
        cur_bg_seq = BG_DEFAULT_BYTES
        cur_fg_inner = b"39"
        cur_bg_inner = b"49"
        cur_fg_idx = -1
        cur_bg_idx = -1
        cursor_r = -1
        cursor_c = -1

        pal_fg_bytes = self._pal_fg_bytes
        pal_fg_inner = self._pal_fg_inner
        pal_bg_bytes = self._pal_bg_bytes
        pal_bg_inner = self._pal_bg_inner
        rgb_fg_bytes = self._rgb_fg_bytes
        rgb_fg_inner = self._rgb_fg_inner
        pal_fg_len = len(pal_fg_bytes)
        pal_bg_len = len(pal_bg_bytes)
        rgb_len = len(rgb_fg_bytes)

        row_prefixes = self._row_move_prefix
        col_suffixes = self._col_move_suffix
        n_row_prefixes = len(row_prefixes)
        n_col_suffixes = len(col_suffixes)
        ascii_bytes = self._ascii_bytes
        braille_bytes = self._braille_bytes
        cp_bytes = self._cp_bytes

        pal_bg_black = self._pal_bg_black
        chars_all: list[list[int]] = grid.chars.view(np.uint32).tolist()
        fg_all: list[list[int]] = grid.fg.tolist()
        bg_all: list[list[int]] = grid.bg.tolist() if has_bg else []
        dirty_mask = self._dirty_mask

        for r in dirty_rows.tolist():
            row_cp = chars_all[r]
            row_fg = fg_all[r]
            row_bg = bg_all[r] if has_bg else None

            k = w - 1
            if row_bg is not None:
                while k >= 0:
                    cp_k = row_cp[k]
                    if cp_k != 32 and cp_k != 0x2800:
                        break
                    bg_k = row_bg[k]
                    if 0 <= bg_k < pal_bg_len and not pal_bg_black[bg_k]:
                        break
                    k -= 1
            else:
                while k >= 0 and (row_cp[k] == 32 or row_cp[k] == 0x2800):
                    k -= 1
            eol_start = k + 1

            cols = range(w) if full_redraw else np.flatnonzero(dirty_mask[r]).tolist()

            if row_bg is None:
                # Fast FG-only path for Braille / no-background frames
                for c in cols:
                    if c >= eol_start:
                        if cursor_r != r or cursor_c != c:
                            if r < n_row_prefixes and c < n_col_suffixes:
                                append(row_prefixes[r])
                                append(col_suffixes[c])
                            else:
                                append(f"\x1b[{r + 1};{c + 1}H".encode("ascii"))
                            cursor_r = r
                            cursor_c = c
                        append(ERASE_EOL_BYTES)
                        break

                    gap = c - cursor_c
                    if cursor_r == r and 0 < gap <= CURSOR_GAP_THRESHOLD:
                        for k in range(cursor_c, c):
                            cp_k = row_cp[k]
                            if cp_k != 32 and cp_k != 0x2800:
                                fg_k = row_fg[k]
                                if fg_k != cur_fg_idx:
                                    cur_fg_idx = fg_k
                                    if 0 <= fg_k < pal_fg_len:
                                        fg_seq = pal_fg_bytes[fg_k]
                                    elif fg_k >= RGB_INDEX_BASE:
                                        q_idx = fg_k - RGB_INDEX_BASE
                                        fg_seq = (
                                            rgb_fg_bytes[q_idx]
                                            if q_idx < rgb_len
                                            else FG_DEFAULT_BYTES
                                        )
                                    else:
                                        fg_seq = FG_DEFAULT_BYTES
                                    if fg_seq != cur_fg_seq:
                                        append(fg_seq)
                                        cur_fg_seq = fg_seq
                            if cp_k < 128:
                                append(ascii_bytes[cp_k])
                            elif 0x2800 <= cp_k < 0x2900:
                                append(braille_bytes[cp_k - 0x2800])
                            else:
                                ch_b = cp_bytes.get(cp_k)
                                if ch_b is None:
                                    ch_b = chr(cp_k).encode()
                                    cp_bytes[cp_k] = ch_b
                                append(ch_b)
                        cursor_c = c
                    elif cursor_r != r or cursor_c != c:
                        if r < n_row_prefixes and c < n_col_suffixes:
                            append(row_prefixes[r])
                            append(col_suffixes[c])
                        else:
                            append(f"\x1b[{r + 1};{c + 1}H".encode("ascii"))
                        cursor_r = r
                        cursor_c = c

                    cp_c = row_cp[c]
                    if cp_c != 32 and cp_c != 0x2800:
                        fg_idx = row_fg[c]
                        if fg_idx != cur_fg_idx:
                            cur_fg_idx = fg_idx
                            if 0 <= fg_idx < pal_fg_len:
                                fg_seq = pal_fg_bytes[fg_idx]
                            elif fg_idx >= RGB_INDEX_BASE:
                                q_idx = fg_idx - RGB_INDEX_BASE
                                fg_seq = (
                                    rgb_fg_bytes[q_idx] if q_idx < rgb_len else FG_DEFAULT_BYTES
                                )
                            else:
                                fg_seq = FG_DEFAULT_BYTES
                            if fg_seq != cur_fg_seq:
                                append(fg_seq)
                                cur_fg_seq = fg_seq

                    if cp_c < 128:
                        append(ascii_bytes[cp_c])
                    elif 0x2800 <= cp_c < 0x2900:
                        append(braille_bytes[cp_c - 0x2800])
                    else:
                        ch_b = cp_bytes.get(cp_c)
                        if ch_b is None:
                            ch_b = chr(cp_c).encode()
                            cp_bytes[cp_c] = ch_b
                        append(ch_b)
                    cursor_c += 1
                continue

            for c in cols:
                if c >= eol_start:
                    if cursor_r != r or cursor_c != c:
                        if r < n_row_prefixes and c < n_col_suffixes:
                            append(row_prefixes[r])
                            append(col_suffixes[c])
                        else:
                            append(f"\x1b[{r + 1};{c + 1}H".encode("ascii"))
                        cursor_r = r
                        cursor_c = c
                    if cur_bg_seq != BG_DEFAULT_BYTES:
                        append(BG_DEFAULT_BYTES)
                        cur_bg_seq = BG_DEFAULT_BYTES
                        cur_bg_inner = b"49"
                        cur_bg_idx = -1
                    append(ERASE_EOL_BYTES)
                    break

                gap = c - cursor_c
                if cursor_r == r and 0 < gap <= CURSOR_GAP_THRESHOLD:
                    for k in range(cursor_c, c):
                        cp_k = row_cp[k]
                        fg_changed = False
                        fg_seq = cur_fg_seq
                        fg_in = cur_fg_inner
                        if cp_k != 32 and cp_k != 0x2800:
                            fg_k = row_fg[k]
                            if fg_k != cur_fg_idx:
                                cur_fg_idx = fg_k
                                if 0 <= fg_k < pal_fg_len:
                                    fg_seq = pal_fg_bytes[fg_k]
                                    fg_in = pal_fg_inner[fg_k]
                                elif fg_k >= RGB_INDEX_BASE:
                                    q_idx = fg_k - RGB_INDEX_BASE
                                    if q_idx < rgb_len:
                                        fg_seq = rgb_fg_bytes[q_idx]
                                        fg_in = rgb_fg_inner[q_idx]
                                    else:
                                        fg_seq = FG_DEFAULT_BYTES
                                        fg_in = b"39"
                                else:
                                    fg_seq = FG_DEFAULT_BYTES
                                    fg_in = b"39"
                                if fg_seq != cur_fg_seq:
                                    fg_changed = True

                        bg_changed = False
                        bg_seq = cur_bg_seq
                        bg_in = cur_bg_inner
                        bg_k = row_bg[k]
                        if bg_k != cur_bg_idx:
                            cur_bg_idx = bg_k
                            if 0 <= bg_k < pal_bg_len:
                                bg_seq = pal_bg_bytes[bg_k]
                                bg_in = pal_bg_inner[bg_k]
                            else:
                                bg_seq = BG_DEFAULT_BYTES
                                bg_in = b"49"
                            if bg_seq != cur_bg_seq:
                                bg_changed = True

                        if fg_changed and bg_changed:
                            append(b"\x1b[")
                            append(fg_in)
                            append(b";")
                            append(bg_in)
                            append(b"m")
                            cur_fg_seq = fg_seq
                            cur_fg_inner = fg_in
                            cur_bg_seq = bg_seq
                            cur_bg_inner = bg_in
                        elif fg_changed:
                            append(fg_seq)
                            cur_fg_seq = fg_seq
                            cur_fg_inner = fg_in
                        elif bg_changed:
                            append(bg_seq)
                            cur_bg_seq = bg_seq
                            cur_bg_inner = bg_in

                        if cp_k < 128:
                            append(ascii_bytes[cp_k])
                        elif 0x2800 <= cp_k < 0x2900:
                            append(braille_bytes[cp_k - 0x2800])
                        else:
                            ch_b = cp_bytes.get(cp_k)
                            if ch_b is None:
                                ch_b = chr(cp_k).encode("utf-8")
                                cp_bytes[cp_k] = ch_b
                            append(ch_b)
                    cursor_c = c
                elif cursor_r != r or cursor_c != c:
                    if r < n_row_prefixes and c < n_col_suffixes:
                        append(row_prefixes[r])
                        append(col_suffixes[c])
                    else:
                        append(f"\x1b[{r + 1};{c + 1}H".encode("ascii"))
                    cursor_r = r
                    cursor_c = c

                cp_c = row_cp[c]
                fg_changed = False
                fg_seq = cur_fg_seq
                fg_in = cur_fg_inner
                if cp_c != 32 and cp_c != 0x2800:
                    fg_idx = row_fg[c]
                    if fg_idx != cur_fg_idx:
                        cur_fg_idx = fg_idx
                        if 0 <= fg_idx < pal_fg_len:
                            fg_seq = pal_fg_bytes[fg_idx]
                            fg_in = pal_fg_inner[fg_idx]
                        elif fg_idx >= RGB_INDEX_BASE:
                            q_idx = fg_idx - RGB_INDEX_BASE
                            if q_idx < rgb_len:
                                fg_seq = rgb_fg_bytes[q_idx]
                                fg_in = rgb_fg_inner[q_idx]
                            else:
                                fg_seq = FG_DEFAULT_BYTES
                                fg_in = b"39"
                        else:
                            fg_seq = FG_DEFAULT_BYTES
                            fg_in = b"39"
                        if fg_seq != cur_fg_seq:
                            fg_changed = True

                bg_changed = False
                bg_seq = cur_bg_seq
                bg_in = cur_bg_inner
                bg_idx = row_bg[c]
                if bg_idx != cur_bg_idx:
                    cur_bg_idx = bg_idx
                    if 0 <= bg_idx < pal_bg_len:
                        bg_seq = pal_bg_bytes[bg_idx]
                        bg_in = pal_bg_inner[bg_idx]
                    else:
                        bg_seq = BG_DEFAULT_BYTES
                        bg_in = b"49"
                    if bg_seq != cur_bg_seq:
                        bg_changed = True

                if fg_changed and bg_changed:
                    append(b"\x1b[")
                    append(fg_in)
                    append(b";")
                    append(bg_in)
                    append(b"m")
                    cur_fg_seq = fg_seq
                    cur_fg_inner = fg_in
                    cur_bg_seq = bg_seq
                    cur_bg_inner = bg_in
                elif fg_changed:
                    append(fg_seq)
                    cur_fg_seq = fg_seq
                    cur_fg_inner = fg_in
                elif bg_changed:
                    append(bg_seq)
                    cur_bg_seq = bg_seq
                    cur_bg_inner = bg_in

                if cp_c < 128:
                    append(ascii_bytes[cp_c])
                elif 0x2800 <= cp_c < 0x2900:
                    append(braille_bytes[cp_c - 0x2800])
                else:
                    ch_b = cp_bytes.get(cp_c)
                    if ch_b is None:
                        ch_b = chr(cp_c).encode("utf-8")
                        cp_bytes[cp_c] = ch_b
                    append(ch_b)
                cursor_c += 1

        if cur_fg_seq != FG_DEFAULT_BYTES or cur_bg_seq != BG_DEFAULT_BYTES:
            append(SGR_RESET_BYTES)
        append(SYNC_END_BYTES)

        payload = b"".join(out)
        self._stream.write(payload)
        self._stream.flush()

        if full_redraw:
            np.copyto(self._emitted_fg_rgb, self._curr_fg_rgb)
            if has_bg:
                np.copyto(self._emitted_bg_rgb, self._curr_bg_rgb)
            else:
                self._emitted_bg_rgb.fill(0)
        else:
            np.copyto(self._prev_chars, grid.chars)  # type: ignore[arg-type]
            np.copyto(self._prev_fg, grid.fg)  # type: ignore[arg-type]
            mask_3d = dirty_mask[:, :, None]
            np.copyto(self._emitted_fg_rgb, self._curr_fg_rgb, where=mask_3d)
            if has_bg:
                np.copyto(self._prev_bg, grid.bg)  # type: ignore[arg-type]
                np.copyto(self._emitted_bg_rgb, self._curr_bg_rgb, where=mask_3d)
        self._prev_palette_version = lut.palette_version

        return payload
