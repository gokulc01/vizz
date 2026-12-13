"""Terminal raw mode, alternate screen, cursor management, and SIGWINCH handling."""

from __future__ import annotations

import os
import shutil
import signal
import sys
import termios
import tty
from types import FrameType
from typing import Callable

ALT_SCREEN_ENTER = b"\x1b[?1049h"
ALT_SCREEN_EXIT = b"\x1b[?1049l"
CURSOR_HIDE = b"\x1b[?25l"
CURSOR_SHOW = b"\x1b[?25h"
SGR_RESET = b"\x1b[0m"


class TerminalManager:
    """Context manager that safely manages raw tty mode and terminal restoration."""

    def __init__(self, on_interrupt: Callable[[], None] | None = None) -> None:
        self._on_interrupt = on_interrupt
        self._stdin_fd: int | None = None
        self._orig_termios: list[object] | None = None
        self._resized = False
        self._prev_sigwinch: object = None
        self._prev_sigint: object = None
        self._prev_sigterm: object = None
        self._active = False

    @staticmethod
    def get_size() -> tuple[int, int]:
        """Return current terminal (columns, rows)."""
        size = shutil.get_terminal_size(fallback=(80, 24))
        return max(1, size.columns), max(1, size.lines)

    def consume_resize(self) -> bool:
        """Return True if SIGWINCH fired since the last check, resetting the flag."""
        if self._resized:
            self._resized = False
            return True
        return False

    def _handle_sigwinch(self, _signum: int, _frame: FrameType | None) -> None:
        self._resized = True

    def _handle_stop_signal(self, _signum: int, _frame: FrameType | None) -> None:
        if self._on_interrupt is not None:
            self._on_interrupt()

    def __enter__(self) -> TerminalManager:
        if sys.stdin.isatty():
            self._stdin_fd = sys.stdin.fileno()
            self._orig_termios = termios.tcgetattr(self._stdin_fd)
            tty.setraw(self._stdin_fd)

        self._prev_sigwinch = signal.getsignal(signal.SIGWINCH)
        signal.signal(signal.SIGWINCH, self._handle_sigwinch)

        if self._on_interrupt is not None:
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._handle_stop_signal)
            signal.signal(signal.SIGTERM, self._handle_stop_signal)

        sys.stdout.buffer.write(ALT_SCREEN_ENTER + CURSOR_HIDE)
        sys.stdout.buffer.flush()
        self._active = True
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._active:
            try:
                sys.stdout.buffer.write(SGR_RESET + CURSOR_SHOW + ALT_SCREEN_EXIT)
                sys.stdout.buffer.flush()
            except OSError:
                pass
            self._active = False

        if self._stdin_fd is not None and self._orig_termios is not None:
            try:
                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._orig_termios)
            except (OSError, termios.error):
                pass
            self._orig_termios = None

        if self._prev_sigwinch is not None:
            signal.signal(signal.SIGWINCH, self._prev_sigwinch)
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)

        # Drain any pending stdin bytes only if tty was active
        if self._stdin_fd is not None and os.isatty(self._stdin_fd):
            try:
                termios.tcflush(self._stdin_fd, termios.TCIFLUSH)
            except (OSError, termios.error):
                pass
