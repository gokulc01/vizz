"""Polar Kaleidoscope: mirror-symmetric stained-glass mandala on HalfBlockCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import HalfBlockCanvas
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import BG_DEFAULT, PALETTE_SIZE, ThemeLUT

_FOLD_CHOICES: tuple[int, ...] = (6, 8, 10, 12)


class KaleidoscopeView:
    """Zero-allocation vectorized polar kaleidoscope rendered via half-blocks."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self._canvas = HalfBlockCanvas(width, height)
        self._r: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._log_r: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._theta: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._a: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._folded: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._u: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._v: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._w1: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._w2: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._pattern: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._dark_mask: NDArray[np.bool_] = np.zeros((0, 0), dtype=np.bool_)

        self._fold_idx: int = 1  # Start at 8-fold symmetry
        self._fold_cooldown: int = 0
        self._rot_angle: float = 0.0
        self._zoom_phase: float = 0.0
        self._warp_phase: float = 0.0
        self._shockwave: float = 0.0
        self._ensure_size(width, height)

    @property
    def symmetry_folds(self) -> int:
        """Current radial mirror symmetry fold count."""
        return _FOLD_CHOICES[self._fold_idx]

    def _ensure_size(self, width: int, plot_height: int) -> None:
        self._canvas.resize(width, plot_height)
        sub_h = self._canvas.sub_height
        if self._r.shape == (sub_h, width):
            return

        scale = max(1.0, min(width, sub_h) * 0.5)
        x = ((np.arange(width, dtype=np.float32) - np.float32((width - 1) * 0.5)) / scale).astype(
            np.float32
        )
        y = ((np.arange(sub_h, dtype=np.float32) - np.float32((sub_h - 1) * 0.5)) / scale).astype(
            np.float32
        )
        xx, yy = np.meshgrid(x, y)

        self._r = np.hypot(xx, yy).astype(np.float32)
        self._log_r = np.log1p(self._r * np.float32(2.0)).astype(np.float32)
        self._theta = np.arctan2(yy, xx).astype(np.float32)

        shape = (sub_h, width)
        self._a = np.zeros(shape, dtype=np.float32)
        self._folded = np.zeros(shape, dtype=np.float32)
        self._u = np.zeros(shape, dtype=np.float32)
        self._v = np.zeros(shape, dtype=np.float32)
        self._w1 = np.zeros(shape, dtype=np.float32)
        self._w2 = np.zeros(shape, dtype=np.float32)
        self._pattern = np.zeros(shape, dtype=np.float32)
        self._dark_mask = np.zeros(shape, dtype=np.bool_)

    def render(
        self,
        grid: CellGrid,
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
        """Render the mirror-symmetric polar kaleidoscope onto ``grid``."""
        _ = lut  # Active theme is applied via HalfBlockCanvas indices during FrameRenderer emit.
        plot_height = max(1, grid.height - row_offset)
        self._ensure_size(grid.width, plot_height)

        bass_c = min(1.0, max(0.0, float(bass)))
        mid_c = min(1.0, max(0.0, float(mid)))
        treble_c = min(1.0, max(0.0, float(treble)))
        beat_c = min(1.0, max(0.0, float(beat_intensity)))
        dt_c = min(0.1, max(0.0, float(dt)))

        if animate:
            if self._fold_cooldown > 0:
                self._fold_cooldown -= 1
            if beat_triggered:
                self._shockwave = min(1.0, self._shockwave + 0.85)
                if self._fold_cooldown == 0:
                    self._fold_idx = (self._fold_idx + 1) % len(_FOLD_CHOICES)
                    self._fold_cooldown = 18

            self._rot_angle = (self._rot_angle + dt_c * (0.14 + 0.65 * mid_c + 0.30 * beat_c)) % (
                2.0 * math.pi
            )
            self._zoom_phase += dt_c * (0.45 + 1.25 * bass_c + 0.90 * beat_c)
            self._warp_phase += dt_c * (0.30 + 0.85 * mid_c + 0.45 * treble_c)
            self._shockwave *= math.exp(-4.5 * dt_c)

        n_folds = _FOLD_CHOICES[self._fold_idx]
        sector = np.float32(2.0 * math.pi / n_folds)
        half_sector = np.float32(0.5 * sector)

        # Twist angle smoothly by radius BEFORE mirror folding so every wedge stays symmetric.
        twist_amp = np.float32(0.22 + 0.35 * mid_c)
        np.multiply(self._log_r, np.float32(2.2), out=self._u)
        np.subtract(self._u, np.float32(self._warp_phase), out=self._u)
        np.sin(self._u, out=self._u)
        np.multiply(self._u, twist_amp, out=self._u)

        np.add(self._theta, np.float32(self._rot_angle), out=self._a)
        np.add(self._a, self._u, out=self._a)
        np.remainder(self._a, sector, out=self._a)
        np.subtract(self._a, half_sector, out=self._folded)
        np.abs(self._folded, out=self._folded)

        # Normalized angle within half-sector [0, pi] guarantees zero-derivative mirror seams.
        np.multiply(self._folded, np.float32(n_folds), out=self._v)
        np.cos(self._v, out=self._w2)

        # Clean radial rings modulated by bass & beat intensity.
        radial_freq = np.float32(3.2 + 2.2 * bass_c + 1.1 * beat_c)
        np.multiply(self._log_r, radial_freq, out=self._u)
        np.subtract(self._u, np.float32(self._zoom_phase), out=self._u)
        np.cos(self._u, out=self._w1)

        # Combine radial and angular standing waves into Chladni-like stained-glass nodal lines.
        np.multiply(self._w1, np.float32(0.55), out=self._u)
        np.multiply(self._w2, np.float32(0.45), out=self._v)
        np.add(self._u, self._v, out=self._u)
        np.abs(self._u, out=self._u)
        np.subtract(np.float32(1.0), self._u, out=self._pattern)
        np.clip(self._pattern, np.float32(0.0), np.float32(1.0), out=self._pattern)
        # Sharpen luminous stained-glass filaments (pattern^3) and add soft petal core glow.
        np.multiply(self._pattern, self._pattern, out=self._v)
        np.multiply(self._v, self._pattern, out=self._pattern)

        np.multiply(self._w1, self._w2, out=self._u)
        np.maximum(np.float32(0.0), self._u, out=self._u)
        np.multiply(self._u, np.float32(0.24 + 0.16 * bass_c), out=self._u)
        np.add(self._pattern, self._u, out=self._pattern)

        # Expanding beat shockwave ring.
        if self._shockwave > 0.02:
            ring_r = np.float32((1.0 - self._shockwave) * 1.5)
            np.subtract(self._r, ring_r, out=self._u)
            np.multiply(self._u, np.float32(5.5), out=self._u)
            np.multiply(self._u, self._u, out=self._u)
            np.negative(self._u, out=self._u)
            np.exp(self._u, out=self._w1)
            np.multiply(self._w1, np.float32(0.45 * self._shockwave), out=self._w1)
            np.add(self._pattern, self._w1, out=self._pattern)

        np.clip(self._pattern, np.float32(0.0), np.float32(1.0), out=self._pattern)

        # Shape palette index with treble boost and crisp dark stained-glass framing.
        np.multiply(self._pattern, np.float32(0.78 + 0.22 * treble_c), out=self._u)
        np.clip(self._u, np.float32(0.0), np.float32(1.0), out=self._u)
        # Quantize into 8 clean theme steps so adjacent cells form low-bandwidth SGR runs.
        np.multiply(self._u, np.float32(7.0), out=self._u)
        np.rint(self._u, out=self._u)
        np.multiply(self._u, np.float32((PALETTE_SIZE - 1) / 7.0), out=self._u)
        np.rint(self._u, out=self._u)

        np.copyto(self._canvas._pixels, self._u, casting="unsafe")
        np.less(self._pattern, np.float32(0.38), out=self._dark_mask)
        self._canvas._pixels[self._dark_mask] = BG_DEFAULT
        self._canvas.blit_to(grid, row_offset=row_offset)
