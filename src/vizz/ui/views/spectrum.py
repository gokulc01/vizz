"""FFT frequency spectrum bar view using Unicode block elements."""

from __future__ import annotations

from numpy.typing import NDArray

from vizz.ui.renderer import CellGrid
from vizz.ui.themes import BG_DEFAULT, FG_HEADER, FG_PEAK, ThemeLUT

BLOCKS = " ▁▂▃▄▅▆▇█"

MODE_LABELS: dict[str, str] = {
    "spectrum": "1/17 Spectrum",
    "vectorscope": "2/17 Stereo Vectorscope",
    "waveform": "3/17 Oscilloscope",
    "mirror_spectrum": "4/17 Stereo Mirror",
    "doom_fire": "5/17 DOOM Fire",
    "wireframe": "6/17 3D Wireframe",
    "terrain": "7/17 Synthwave Terrain",
    "lorenz": "8/17 Lorenz Attractor",
    "helix": "9/17 3D Double Helix",
    "tunnel": "10/17 Wormhole Tunnel",
    "orbital": "11/17 Orbital Harmonics",
    "radial": "12/17 Radial Spectrum",
    "kaleidoscope": "13/17 Kaleidoscope",
    "moire": "14/17 Moire Waves",
    "mesh_grid": "15/17 3D Ripple Mesh",
    "gravity_swarm": "16/17 Gravity Swarm",
    "line_ripple": "17/17 3D Line Ripple",
}


def write_status_bar(
    grid: CellGrid,
    *,
    mode: str,
    theme: str,
    backend: str,
    gain: float,
    smoothing: float,
    fps: float,
    paused: bool,
    fx: str = "off",
    speed: float = 1.0,
    auto_scale: bool = True,
) -> int:
    """Write status header to row 0 if height >= 3. Returns plot row_offset."""
    if grid.height < 3:
        return 0
    _ = backend
    state = "PAUSED" if paused else f"{fps:.0f}fps"
    agc_lbl = "on" if auto_scale else "off"
    label = MODE_LABELS.get(mode, mode)
    badge = f" [{label}]"
    rest = (
        f" theme:{theme} fx:{fx} agc:{agc_lbl} "
        f"g:{gain:.1f} sm:{smoothing:.2f} spd:{speed:.1f}x {state}"
    )
    grid.set_text(0, 0, badge[: grid.width], fg_idx=FG_PEAK)
    if len(badge) < grid.width:
        grid.set_text(
            0,
            len(badge),
            rest[: grid.width - len(badge)].ljust(grid.width - len(badge)),
            fg_idx=FG_HEADER,
        )
    return 1


class SpectrumView:
    """Renders normalized [0.0, 1.0] spectrum bins with sub-character resolution."""

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
        peaks: NDArray[object] | None,
        *,
        lut: ThemeLUT,
        row_offset: int = 0,
    ) -> None:
        """Draw spectrum bars into ``grid`` starting at ``row_offset``."""
        plot_height = max(1, grid.height - row_offset)
        num_bins = min(grid.width, len(bins))
        total_eighths = plot_height * 8
        bar_eighths = [
            int(round(min(1.0, max(0.0, float(bins[x]))) * total_eighths)) for x in range(num_bins)
        ]

        peak_rows: list[int] | None = None
        if peaks is not None and len(peaks) >= num_bins:
            peak_rows = [
                min(plot_height - 1, max(0, int(float(peaks[x]) * (plot_height - 1))))
                if float(peaks[x]) > 0.02
                else -1
                for x in range(num_bins)
            ]

        row_indices = lut.row_indices
        for row in range(plot_height):
            # row=0 is bottom of plot, dest_r is top-down row index in grid
            dest_r = row_offset + (plot_height - 1 - row)
            row_base = row * 8
            fg_idx = row_indices[min(row, len(row_indices) - 1)]
            row_chars = grid.chars[dest_r]
            row_fg = grid.fg[dest_r]
            row_bg = grid.bg[dest_r]

            for x in range(num_bins):
                fill = bar_eighths[x] - row_base
                if fill >= 8:
                    row_chars[x] = BLOCKS[8]
                    row_fg[x] = fg_idx
                    row_bg[x] = BG_DEFAULT
                elif fill > 0:
                    row_chars[x] = BLOCKS[fill]
                    row_fg[x] = fg_idx
                    row_bg[x] = BG_DEFAULT
                elif peak_rows is not None and peak_rows[x] == row:
                    row_chars[x] = "─"
                    row_fg[x] = FG_PEAK
                    row_bg[x] = BG_DEFAULT
