"""Non-blocking keyboard input handler via select.select."""

from __future__ import annotations

import os
import select
import sys
from enum import Enum, auto


class Action(Enum):
    """Live user control actions."""

    NONE = auto()
    CYCLE_MODE_NEXT = auto()
    CYCLE_MODE_PREV = auto()
    CYCLE_THEME = auto()
    CYCLE_THEME_PREV = auto()
    GAIN_UP = auto()
    GAIN_DOWN = auto()
    SMOOTH_UP = auto()
    SMOOTH_DOWN = auto()
    SPEED_UP = auto()
    SPEED_DOWN = auto()
    CYCLE_FPS = auto()
    CYCLE_FX = auto()
    TOGGLE_AGC = auto()
    TOGGLE_HUD = auto()
    TOGGLE_PAUSE = auto()
    QUIT = auto()


KEY_MAP: dict[str, Action] = {
    "m": Action.CYCLE_MODE_NEXT,
    "M": Action.CYCLE_MODE_NEXT,
    "\t": Action.CYCLE_MODE_NEXT,
    "t": Action.CYCLE_THEME,
    "T": Action.CYCLE_THEME_PREV,
    "+": Action.GAIN_UP,
    "=": Action.GAIN_UP,
    "-": Action.GAIN_DOWN,
    "_": Action.GAIN_DOWN,
    "]": Action.SMOOTH_UP,
    "[": Action.SMOOTH_DOWN,
    ".": Action.SPEED_UP,
    ">": Action.SPEED_UP,
    ",": Action.SPEED_DOWN,
    "<": Action.SPEED_DOWN,
    "f": Action.CYCLE_FPS,
    "F": Action.CYCLE_FPS,
    "x": Action.CYCLE_FX,
    "X": Action.CYCLE_FX,
    "g": Action.TOGGLE_AGC,
    "G": Action.TOGGLE_AGC,
    "v": Action.TOGGLE_HUD,
    "V": Action.TOGGLE_HUD,
    " ": Action.TOGGLE_PAUSE,
    "q": Action.QUIT,
    "Q": Action.QUIT,
    "\x03": Action.QUIT,  # Ctrl+C
}


class InputHandler:
    """Polls stdin without blocking the 60 FPS render loop."""

    def __init__(self, fd: int | None = None) -> None:
        if fd is not None:
            self._fd: int | None = fd
        elif sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
        else:
            self._fd = None

    def poll(self) -> list[Action]:
        """Return all pending key actions without blocking."""
        if self._fd is None:
            return []

        actions: list[Action] = []
        while True:
            ready, _, _ = select.select([self._fd], [], [], 0.0)
            if not ready:
                break
            chunk = os.read(self._fd, 32)
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="ignore")
            i = 0
            while i < len(text):
                ch = text[i]
                if ch == "\x1b" and i + 1 < len(text) and text[i + 1] == "[":
                    # Handle Shift+Tab (\x1b[Z) and skip other CSI escape sequences
                    if i + 2 < len(text) and text[i + 2] == "Z":
                        actions.append(Action.CYCLE_MODE_PREV)
                        i += 3
                        continue
                    i += 2
                    while i < len(text) and not ("@" <= text[i] <= "~"):
                        i += 1
                    i += 1
                    continue
                action = KEY_MAP.get(ch)
                if action is not None:
                    actions.append(action)
                i += 1
        return actions
