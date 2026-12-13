"""Layer 3: Terminal rendering and input handling (Consumer)."""

from __future__ import annotations

from visualizer.ui.canvas import BrailleCanvas, HalfBlockCanvas
from visualizer.ui.input import Action, InputHandler
from visualizer.ui.postprocess import FXMode, PostProcessor
from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.terminal import TerminalManager
from visualizer.ui.themes import (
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
