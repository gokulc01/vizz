"""Immutable configuration and runtime state for the visualizer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar


class VisualMode(StrEnum):
    """Available terminal visualization modes."""

    SPECTRUM = "spectrum"
    VECTORSCOPE = "vectorscope"
    WAVEFORM = "waveform"
    MIRROR_SPECTRUM = "mirror_spectrum"
    DOOM_FIRE = "doom_fire"
    WIREFRAME = "wireframe"
    TERRAIN = "terrain"
    LORENZ = "lorenz"
    HELIX = "helix"
    TUNNEL = "tunnel"
    ORBITAL = "orbital"
    RADIAL = "radial"
    KALEIDOSCOPE = "kaleidoscope"
    MOIRE = "moire"
    MESH_GRID = "mesh_grid"
    GRAVITY_SWARM = "gravity_swarm"
    LINE_RIPPLE = "line_ripple"

    def next(self) -> VisualMode:
        """Cycle forward to the next visualization mode (Tab / m)."""
        members = list(VisualMode)
        idx = members.index(self)
        return members[(idx + 1) % len(members)]

    def prev(self) -> VisualMode:
        """Cycle backward to the previous visualization mode (Shift+Tab)."""
        members = list(VisualMode)
        idx = members.index(self)
        return members[(idx - 1) % len(members)]


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Audio capture settings."""

    sample_rate: int = 48_000
    channels: int = 2
    block_size: int = 512
    latency_ms: int = 20
    backend: str = "auto"
    device: str | None = None


@dataclass(frozen=True, slots=True)
class DSPConfig:
    """Digital signal processing settings."""

    fft_size: int = 2048
    min_freq_hz: float = 20.0
    max_freq_hz: float = 16_000.0
    min_db: float = -65.0
    max_db: float = 0.0
    peak_decay: float = 0.85


@dataclass(frozen=True, slots=True)
class VisualizerConfig:
    """Top-level visualizer configuration."""

    audio: AudioConfig = AudioConfig()
    dsp: DSPConfig = DSPConfig()
    target_fps: int = 60
    ring_capacity: int = 16_384
    initial_mode: VisualMode = VisualMode.SPECTRUM
    initial_theme: str = "cyberpunk"
    initial_gain: float = 1.0
    initial_smoothing: float = 0.65
    initial_speed: float = 1.0


FPS_PRESETS: tuple[int, ...] = (15, 30, 60, 90)


@dataclass(slots=True)
class RuntimeState:
    """Mutable runtime parameters controlled via live keybindings."""

    mode: VisualMode = VisualMode.SPECTRUM
    theme_index: int = 0
    gain: float = 1.0
    smoothing: float = 0.65
    speed: float = 1.0
    target_fps: int = 60
    fx_mode: str = "off"
    auto_scale: bool = True
    show_hud: bool = True
    paused: bool = False
    running: bool = True
    fps_actual: float = 0.0

    MIN_GAIN: float = 0.1
    MAX_GAIN: float = 8.0
    MIN_SMOOTHING: float = 0.05
    MAX_SMOOTHING: float = 0.95
    MIN_SPEED: ClassVar[float] = 0.2
    MAX_SPEED: ClassVar[float] = 3.0

    def cycle_fps(self) -> int:
        """Cycle target FPS through 15 -> 30 -> 60 -> 90."""
        try:
            idx = FPS_PRESETS.index(self.target_fps)
        except ValueError:
            idx = 2  # default 60
        self.target_fps = FPS_PRESETS[(idx + 1) % len(FPS_PRESETS)]
        return self.target_fps

    def adjust_gain(self, delta: float) -> None:
        """Clamp and update input gain."""
        self.gain = min(self.MAX_GAIN, max(self.MIN_GAIN, round(self.gain + delta, 2)))

    def adjust_smoothing(self, delta: float) -> None:
        """Clamp and update smoothing factor."""
        self.smoothing = min(
            self.MAX_SMOOTHING,
            max(self.MIN_SMOOTHING, round(self.smoothing + delta, 2)),
        )

    def adjust_speed(self, delta: float) -> None:
        """Clamp and update visual animation speed multiplier."""
        self.speed = min(
            self.MAX_SPEED,
            max(self.MIN_SPEED, round(self.speed + delta, 2)),
        )
