"""Layer 3: Terminal rendering and input handling (Consumer)."""

from __future__ import annotations

from vizz.ui.canvas import BrailleCanvas, HalfBlockCanvas
from vizz.ui.input import Action, InputHandler
from vizz.ui.postprocess import FXMode, PostProcessor
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.terminal import TerminalManager
from vizz.ui.themes import (
    FG_DEFAULT,
    FG_HEADER,
    FG_PEAK,
    THEMES,
    Theme,
    ThemeLUT,
    get_theme,
)

__all__ = [
    "Action",
    "BrailleCanvas",
    "CellGrid",
    "FG_DEFAULT",
    "FG_HEADER",
    "FG_PEAK",
    "FXMode",
    "FrameRenderer",
    "HalfBlockCanvas",
    "InputHandler",
    "PostProcessor",
    "THEMES",
    "TerminalManager",
    "Theme",
    "ThemeLUT",
    "get_theme",
]
