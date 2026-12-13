"""24-bit Truecolor ANSI gradient themes with quantized & 256-entry RGB lookup tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

RGB = tuple[int, int, int]
PALETTE_SIZE = 64
FG_DEFAULT = -1
BG_DEFAULT = -1
FG_PEAK = PALETTE_SIZE
FG_HEADER = PALETTE_SIZE + 1
RGB_INDEX_BASE = 1000


@dataclass(frozen=True, slots=True)
class Theme:
    """Gradient color palette for 24-bit Truecolor rendering."""

    name: str
    stops: tuple[RGB, ...]
    peak_rgb: RGB
    header_rgb: RGB


THEMES: tuple[Theme, ...] = (
    Theme(
        name="cyberpunk",
        stops=((0, 215, 255), (140, 82, 255), (255, 45, 149)),
        peak_rgb=(255, 240, 180),
        header_rgb=(170, 210, 255),
    ),
    Theme(
        name="nord",
        stops=((59, 82, 139), (94, 129, 172), (136, 192, 208), (216, 222, 233)),
        peak_rgb=(235, 203, 139),
        header_rgb=(163, 190, 208),
    ),
    Theme(
        name="ember",
        stops=((140, 20, 20), (235, 95, 25), (255, 205, 65)),
        peak_rgb=(255, 250, 220),
        header_rgb=(255, 190, 120),
    ),
    Theme(
        name="monochrome",
        stops=((75, 75, 80), (165, 165, 175), (245, 245, 250)),
        peak_rgb=(255, 255, 255),
        header_rgb=(200, 200, 210),
    ),
    Theme(
        name="synthwave",
        stops=((36, 20, 92), (185, 35, 195), (255, 55, 165), (30, 225, 255)),
        peak_rgb=(255, 248, 255),
        header_rgb=(140, 235, 255),
    ),
    Theme(
        name="aurora",
        stops=((22, 48, 72), (18, 125, 132), (48, 215, 140), (110, 238, 235), (220, 250, 255)),
        peak_rgb=(235, 255, 250),
        header_rgb=(150, 240, 225),
    ),
    Theme(
        name="magma",
        stops=((24, 12, 28), (165, 24, 38), (242, 110, 20), (255, 225, 140)),
        peak_rgb=(255, 252, 225),
        header_rgb=(255, 185, 110),
    ),
    Theme(
        name="tokyo_night",
        stops=((36, 42, 74), (86, 95, 215), (125, 207, 255), (187, 154, 247)),
        peak_rgb=(224, 236, 255),
        header_rgb=(169, 177, 214),
    ),
    Theme(
        name="catppuccin",
        stops=((49, 50, 68), (203, 166, 247), (116, 199, 236), (250, 179, 135), (245, 224, 220)),
        peak_rgb=(245, 224, 220),
        header_rgb=(186, 194, 222),
    ),
    Theme(
        name="gruvbox",
        stops=((60, 56, 54), (204, 36, 29), (214, 93, 14), (250, 189, 47), (251, 241, 199)),
        peak_rgb=(251, 241, 199),
        header_rgb=(235, 219, 178),
    ),
    Theme(
        name="abyss",
        stops=((10, 28, 66), (24, 88, 195), (28, 205, 195), (170, 255, 235)),
        peak_rgb=(220, 255, 250),
        header_rgb=(135, 225, 235),
    ),
    Theme(
        name="acid_cyber",
        stops=((18, 22, 20), (75, 235, 45), (235, 245, 40), (255, 65, 185)),
        peak_rgb=(255, 230, 248),
        header_rgb=(185, 255, 110),
    ),
    Theme(
        name="vaporwave",
        stops=((64, 32, 78), (235, 95, 145), (255, 175, 125), (135, 248, 225)),
        peak_rgb=(245, 255, 250),
        header_rgb=(255, 195, 220),
    ),
    Theme(
        name="phosphor_green",
        stops=((12, 42, 18), (28, 135, 52), (65, 240, 105), (205, 255, 215)),
        peak_rgb=(232, 255, 238),
        header_rgb=(130, 245, 155),
    ),
    Theme(
        name="phosphor_amber",
        stops=((45, 24, 8), (185, 98, 15), (255, 182, 42), (255, 242, 195)),
        peak_rgb=(255, 248, 220),
        header_rgb=(255, 205, 115),
    ),
    Theme(
        name="rgb_loop",
        stops=((0, 0, 0), (255, 40, 120), (40, 240, 200)),
        peak_rgb=(255, 255, 255),
        header_rgb=(210, 235, 255),
    ),
)

_THEME_256_CACHE: dict[str, NDArray[np.uint8]] = {}
_THEME_PALETTE_CACHE: dict[str, tuple[list[str], list[str], NDArray[np.uint8], str, str]] = {}


def _build_hsv_ring_256() -> NDArray[np.float32]:
    """Precompute a 256-entry seamless 360-degree HSV hue ring (S=0.95, V=255)."""
    ring = np.zeros((256, 3), dtype=np.float32)
    h = np.arange(256, dtype=np.float32) * np.float32(6.0 / 256.0)
    sector = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    s = np.float32(0.95)
    v = np.float32(255.0)
    p = v * (np.float32(1.0) - s)
    q = v * (np.float32(1.0) - s * f)
    t = v * (np.float32(1.0) - s * (np.float32(1.0) - f))

    m0 = sector == 0
    m1 = sector == 1
    m2 = sector == 2
    m3 = sector == 3
    m4 = sector == 4
    m5 = sector == 5
    ring[m0, 0], ring[m0, 1], ring[m0, 2] = v, t[m0], p
    ring[m1, 0], ring[m1, 1], ring[m1, 2] = q[m1], v, p
    ring[m2, 0], ring[m2, 1], ring[m2, 2] = p, v, t[m2]
    ring[m3, 0], ring[m3, 1], ring[m3, 2] = p, q[m3], v
    ring[m4, 0], ring[m4, 1], ring[m4, 2] = t[m4], p, v
    ring[m5, 0], ring[m5, 1], ring[m5, 2] = v, p, q[m5]
    return ring


_HSV_RING_256: NDArray[np.float32] = _build_hsv_ring_256()
_VAL_RAMP_256: NDArray[np.float32] = (
    np.arange(256, dtype=np.float32) / np.float32(255.0)
) ** np.float32(0.75)
_VAL_RAMP_256[0] = np.float32(0.0)
_VAL_RAMP_256 = _VAL_RAMP_256[:, None]
_HUE_OFFSETS_256: NDArray[np.int32] = np.rint(np.linspace(0.0, 107.0, 256)).astype(np.int32)
_PALETTE_SAMPLE_IDX: NDArray[np.int32] = np.array(
    [min(255, int(round(i * 255.0 / max(1, PALETTE_SIZE - 1)))) for i in range(PALETTE_SIZE)],
    dtype=np.int32,
)


def get_theme(name_or_index: str | int) -> tuple[int, Theme]:
    """Resolve a theme by name or index, returning (index, Theme)."""
    if isinstance(name_or_index, int):
        idx = name_or_index % len(THEMES)
        return idx, THEMES[idx]

    target = name_or_index.lower()
    for idx, theme in enumerate(THEMES):
        if theme.name == target:
            return idx, theme
    return 0, THEMES[0]


def quantize_rgb(rgb: RGB, step: int = 1) -> RGB:
    """Quantize 8-bit RGB channels (step=1 preserves full 24-bit Truecolor)."""
    if step <= 1:
        return rgb
    return (
        min(255, (rgb[0] // step) * step),
        min(255, (rgb[1] // step) * step),
        min(255, (rgb[2] // step) * step),
    )


def build_theme_lut_256(theme: Theme) -> NDArray[np.uint8]:
    """Build and cache a vectorized (256, 3) uint8 RGB LUT for ``theme``."""
    cached = _THEME_256_CACHE.get(theme.name)
    if cached is not None:
        return cached

    stops = np.asarray(theme.stops, dtype=np.float32)
    if len(stops) == 1:
        lut = np.repeat(stops, 256, axis=0)
    else:
        xp = np.linspace(0.0, 255.0, len(stops), dtype=np.float32)
        x = np.arange(256, dtype=np.float32)
        lut = np.empty((256, 3), dtype=np.uint8)
        for ch in range(3):
            lut[:, ch] = np.clip(np.rint(np.interp(x, xp, stops[:, ch])), 0, 255).astype(np.uint8)

    _THEME_256_CACHE[theme.name] = lut
    return lut


def _build_theme_palettes(
    theme: Theme,
) -> tuple[list[str], list[str], NDArray[np.uint8], str, str]:
    """Build and cache quantized fg/bg ANSI palettes and RGB array for ``theme``."""
    cached = _THEME_PALETTE_CACHE.get(theme.name)
    if cached is not None:
        return cached

    lut_256 = build_theme_lut_256(theme)
    fg_list: list[str] = []
    bg_list: list[str] = []
    rgb_vals = np.zeros((PALETTE_SIZE + 3, 3), dtype=np.uint8)

    for i in range(PALETTE_SIZE):
        idx_256 = min(255, int(round(i * 255.0 / max(1, PALETTE_SIZE - 1))))
        r, g, b = (int(lut_256[idx_256, 0]), int(lut_256[idx_256, 1]), int(lut_256[idx_256, 2]))
        q_rgb = quantize_rgb((r, g, b))
        fg_list.append(ThemeLUT.rgb_fg(q_rgb))
        bg_list.append(ThemeLUT.rgb_bg(q_rgb))
        rgb_vals[i] = q_rgb

    peak_q = quantize_rgb(theme.peak_rgb)
    head_q = quantize_rgb(theme.header_rgb)
    peak_ansi = ThemeLUT.rgb_fg(peak_q)
    header_ansi = ThemeLUT.rgb_fg(head_q)

    fg_list.append(peak_ansi)  # index FG_PEAK = 64
    fg_list.append(header_ansi)  # index FG_HEADER = 65
    rgb_vals[FG_PEAK] = peak_q
    rgb_vals[FG_HEADER] = head_q
    rgb_vals[PALETTE_SIZE + 2] = (0, 0, 0)  # fallback for FG_DEFAULT (-1)

    result = (fg_list, bg_list, rgb_vals, peak_ansi, header_ansi)
    _THEME_PALETTE_CACHE[theme.name] = result
    return result


class ThemeLUT:
    """Precomputed quantized Truecolor ANSI lookup tables for fg/bg and rows."""

    _RGB_FG_TABLE: list[str] | None = None

    def __init__(self, theme: Theme, height: int) -> None:
        self._theme = theme
        self._height = 0
        self.palette_version: int = 0
        self._is_dynamic: bool = False
        self._rgb_phase: float = 0.0
        self._rgb_speed: float = 0.11

        self._dyn_lut_256: NDArray[np.uint8] = np.zeros((256, 3), dtype=np.uint8)
        self._dyn_palette_fg: list[str] = [""] * (PALETTE_SIZE + 2)
        self._dyn_palette_bg: list[str] = [""] * PALETTE_SIZE
        self._dyn_palette_rgb: NDArray[np.uint8] = np.zeros((PALETTE_SIZE + 3, 3), dtype=np.uint8)
        self._dyn_hue_idx: NDArray[np.int32] = np.zeros(256, dtype=np.int32)
        self._dyn_work_f32: NDArray[np.float32] = np.zeros((256, 3), dtype=np.float32)

        self.lut_256: NDArray[np.uint8] = build_theme_lut_256(theme)
        self.palette_fg: list[str] = []
        self.palette_bg: list[str] = []
        self.palette_rgb_vals: NDArray[np.uint8] = np.zeros((PALETTE_SIZE + 3, 3), dtype=np.uint8)
        self.row_indices: list[int] = []
        self.row_ansi: list[str] = []
        self.peak_ansi: str = self.rgb_fg(theme.peak_rgb)
        self.header_ansi: str = self.rgb_fg(theme.header_rgb)
        if ThemeLUT._RGB_FG_TABLE is None:
            ThemeLUT._RGB_FG_TABLE = [
                f"\x1b[38;2;{r * 36};{g * 36};{b * 36}m"
                for r in range(8)
                for g in range(8)
                for b in range(8)
            ]
        self.rgb_fg_table: list[str] = ThemeLUT._RGB_FG_TABLE
        self.rebuild(theme, height)

    @staticmethod
    def rgb_fg(rgb: RGB) -> str:
        """Format a 24-bit foreground Truecolor ANSI sequence."""
        return f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m"

    @staticmethod
    def rgb_bg(rgb: RGB) -> str:
        """Format a 24-bit background Truecolor ANSI sequence."""
        return f"\x1b[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m"

    @staticmethod
    def quantize_level(value: float) -> int:
        """Map normalized intensity [0.0, 1.0] to quantized palette index [0, 63]."""
        clamped = min(1.0, max(0.0, value))
        return min(PALETTE_SIZE - 1, int(clamped * (PALETTE_SIZE - 1) + 0.5))

    @property
    def theme(self) -> Theme:
        return self._theme

    @property
    def height(self) -> int:
        return self._height

    def fg_sequence(self, idx: int) -> str:
        """Return ANSI fg sequence for a quantized index (or FG_DEFAULT)."""
        if idx < 0:
            return "\x1b[39m"
        if idx < len(self.palette_fg):
            return self.palette_fg[idx]
        return "\x1b[39m"

    def bg_sequence(self, idx: int) -> str:
        """Return ANSI bg sequence for a quantized index (or BG_DEFAULT)."""
        if idx < 0 or idx >= PALETTE_SIZE:
            return "\x1b[49m"
        return self.palette_bg[idx]

    def _sync_rgb_loop(self) -> None:
        """Update dynamic rgb_loop LUT and ANSI palettes in-place with zero allocations."""
        shift = int(self._rgb_phase * 256.0) & 255
        np.add(_HUE_OFFSETS_256, shift, out=self._dyn_hue_idx)
        np.bitwise_and(self._dyn_hue_idx, 255, out=self._dyn_hue_idx)
        np.take(_HSV_RING_256, self._dyn_hue_idx, axis=0, out=self._dyn_work_f32)
        np.multiply(self._dyn_work_f32, _VAL_RAMP_256, out=self._dyn_work_f32)
        np.rint(self._dyn_work_f32, out=self._dyn_work_f32)
        np.clip(self._dyn_work_f32, 0.0, 255.0, out=self._dyn_work_f32)
        np.copyto(self._dyn_lut_256, self._dyn_work_f32, casting="unsafe")
        self._dyn_lut_256[0] = 0

        np.take(
            self._dyn_lut_256,
            _PALETTE_SAMPLE_IDX,
            axis=0,
            out=self._dyn_palette_rgb[:PALETTE_SIZE],
        )
        rgb_arr = self._dyn_palette_rgb
        fg_list = self._dyn_palette_fg
        bg_list = self._dyn_palette_bg
        for i in range(PALETTE_SIZE):
            r = int(rgb_arr[i, 0])
            g = int(rgb_arr[i, 1])
            b = int(rgb_arr[i, 2])
            fg_list[i] = f"\x1b[38;2;{r};{g};{b}m"
            bg_list[i] = f"\x1b[48;2;{r};{g};{b}m"

        peak_idx = (shift + 170) & 255
        pr = min(255, int(_HSV_RING_256[peak_idx, 0] * 0.45 + 140))
        pg = min(255, int(_HSV_RING_256[peak_idx, 1] * 0.45 + 140))
        pb = min(255, int(_HSV_RING_256[peak_idx, 2] * 0.45 + 140))
        rgb_arr[FG_PEAK, 0] = pr
        rgb_arr[FG_PEAK, 1] = pg
        rgb_arr[FG_PEAK, 2] = pb
        self.peak_ansi = f"\x1b[38;2;{pr};{pg};{pb}m"
        fg_list[FG_PEAK] = self.peak_ansi

        head_idx = (shift + 64) & 255
        hr = int(_HSV_RING_256[head_idx, 0])
        hg = int(_HSV_RING_256[head_idx, 1])
        hb = int(_HSV_RING_256[head_idx, 2])
        rgb_arr[FG_HEADER, 0] = hr
        rgb_arr[FG_HEADER, 1] = hg
        rgb_arr[FG_HEADER, 2] = hb
        self.header_ansi = f"\x1b[38;2;{hr};{hg};{hb}m"
        fg_list[FG_HEADER] = self.header_ansi

        if self.row_indices:
            self.row_ansi = [fg_list[idx] for idx in self.row_indices]

    def update(self, dt: float) -> bool:
        """Advance dynamic theme phase by ``dt`` seconds (no-op for static themes)."""
        if not self._is_dynamic:
            return False
        self._rgb_phase = (self._rgb_phase + max(0.0, float(dt)) * self._rgb_speed) % 1.0
        self._sync_rgb_loop()
        self.palette_version += 1
        return True

    def rebuild(self, theme: Theme, height: int) -> None:
        """Swap to cached palette for ``theme`` and recompute row indices for ``height``."""
        height = max(1, height)
        if theme == self._theme and height == self._height and self.palette_fg:
            return
        self._theme = theme
        self._height = height
        self._is_dynamic = theme.name == "rgb_loop"

        denom_h = max(1, height - 1)
        self.row_indices = [self.quantize_level(row / denom_h) for row in range(height)]

        if self._is_dynamic:
            self.lut_256 = self._dyn_lut_256
            self.palette_fg = self._dyn_palette_fg
            self.palette_bg = self._dyn_palette_bg
            self.palette_rgb_vals = self._dyn_palette_rgb
            self._sync_rgb_loop()
        else:
            self.lut_256 = build_theme_lut_256(theme)
            (
                self.palette_fg,
                self.palette_bg,
                self.palette_rgb_vals,
                self.peak_ansi,
                self.header_ansi,
            ) = _build_theme_palettes(theme)
            self.row_ansi = [self.palette_fg[idx] for idx in self.row_indices]

        self.palette_version += 1
