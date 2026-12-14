"""Synthwave Terrain Flyover: 3D receding FFT wireframe landscape on BrailleCanvas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vizz.ui.canvas import BrailleCanvas
from vizz.ui.math3d import project_clipped_segment, project_points
from vizz.ui.renderer import CellGrid
from vizz.ui.themes import PALETTE_SIZE, ThemeLUT


class SynthwaveTerrainView:
    """Receding 3D synthwave wireframe terrain sculpted by rolling FFT history."""

    def __init__(
        self,
        width: int = 80,
        height: int = 24,
        *,
        rows: int = 22,
        cols: int = 20,
    ) -> None:
        self._rows = max(4, rows)
        self._cols = max(6, cols)
        self._canvas = BrailleCanvas(width, height)

        # Preallocated heightfield ring buffer (rows, cols); head points to next write slot
        self._heights: NDArray[np.float32] = np.zeros((self._rows, self._cols), dtype=np.float32)
        self._head = 0
        self._z_frac = 0.0

        # Synthwave canyon envelope: limited center valley movement + tall outer mountain ridges
        x_norm = np.linspace(-1.0, 1.0, self._cols, dtype=np.float32)
        abs_x = np.abs(x_norm)
        canyon = 0.26 + 0.74 * np.power(abs_x, 1.65)
        self._canyon_env: NDArray[np.float32] = np.clip(canyon, 0.26, 1.0).astype(np.float32)

        # Preallocated 3D vertex buffer (rows * cols, 3) and X/Z coordinates
        self._x_coords: NDArray[np.float32] = np.linspace(-7.2, 7.2, self._cols, dtype=np.float32)
        self._verts_3d: NDArray[np.float32] = np.zeros(
            (self._rows * self._cols, 3), dtype=np.float32
        )
        self._ordered_h: NDArray[np.float32] = np.zeros((self._rows, self._cols), dtype=np.float32)
        self._bright_grid: NDArray[np.float32] = np.zeros(
            (self._rows, self._cols), dtype=np.float32
        )
        self._fg_grid: NDArray[np.int16] = np.zeros((self._rows, self._cols), dtype=np.int16)
        self._row_indices: NDArray[np.float32] = np.arange(self._rows, dtype=np.float32)
        self._z_rows: NDArray[np.float32] = np.zeros(self._rows, dtype=np.float32)
        self._bin_sample_idx: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._near_z = 0.45
        self._far_z = 18.5
        self._dz = (self._far_z - self._near_z) / max(1, self._rows - 1)

    @property
    def heights(self) -> NDArray[np.float32]:
        """Expose preallocated heightfield ring buffer for testing."""
        return self._heights

    @property
    def z_frac(self) -> float:
        """Current fractional sub-row scroll offset in [0.0, 1.0)."""
        return self._z_frac

    def reset(self) -> None:
        """Reset heightfield and scroll state."""
        self._heights.fill(0.0)
        self._head = 0
        self._z_frac = 0.0

    def _seed_horizon_row(self, bins: NDArray[object]) -> None:
        """Write a new FFT-sculpted row into the ring buffer and advance head."""
        n = len(bins)
        row = self._heights[self._head]
        if n == 0:
            row.fill(0.0)
        else:
            if self._bin_sample_idx.shape[0] != self._cols or (
                n > 1 and self._bin_sample_idx[-1] >= n
            ):
                self._bin_sample_idx = np.linspace(0, max(0, n - 1), self._cols, dtype=np.intp)
            sampled = np.asarray(bins, dtype=np.float32)[self._bin_sample_idx]
            np.multiply(sampled, self._canyon_env, out=row)
            np.clip(row, 0.0, 1.0, out=row)
        self._head = (self._head + 1) % self._rows

    def _draw_horizon_sun(
        self,
        sub_w: int,
        sub_h: int,
        horizon_sy: int,
        bass: float,
        lut: ThemeLUT,
    ) -> None:
        """Draw a compact retro synthwave sun arc above the far horizon."""
        cx = sub_w * 0.5
        radius = max(4.5, min(sub_w * 0.12, sub_h * 0.25) * (1.0 + 0.14 * bass))
        sun_fg = lut.quantize_level(min(1.0, 0.55 + 0.45 * bass))

        steps = 24
        prev_x: int | None = None
        prev_y: int | None = None
        for i in range(steps + 1):
            theta = math.pi * (i / steps)
            sx = int(round(cx + math.cos(theta) * radius))
            sy = int(round(horizon_sy - math.sin(theta) * radius))
            if prev_x is not None and prev_y is not None:
                self._canvas.draw_line(prev_x, prev_y, sx, sy, sun_fg)
            prev_x, prev_y = sx, sy

        # Retro scanline bars across the sun disc
        for frac in (0.26, 0.52, 0.76):
            dy = radius * frac
            half_chord = math.sqrt(max(0.0, radius * radius - dy * dy))
            sy = int(round(horizon_sy - dy))
            if 0 <= sy < sub_h:
                x0 = int(round(cx - half_chord))
                x1 = int(round(cx + half_chord))
                self._canvas.draw_line(x0, sy, x1, sy, sun_fg)

    def render(
        self,
        grid: CellGrid,
        bins: NDArray[object],
        *,
        bass: float = 0.0,
        treble: float = 0.0,
        beat_intensity: float = 0.0,
        lut: ThemeLUT,
        dt: float = 1.0 / 60.0,
        row_offset: int = 0,
        animate: bool = True,
    ) -> None:
        """Advance terrain scroll, project 3D grid, and render back-to-front."""
        plot_height = max(1, grid.height - row_offset)
        self._canvas.resize(grid.width, plot_height)
        self._canvas.clear()

        sub_w = self._canvas.sub_width
        sub_h = self._canvas.sub_height
        if sub_w < 4 or sub_h < 4:
            return

        if animate:
            speed = 6.5 + 10.0 * min(1.0, max(0.0, beat_intensity))
            self._z_frac += max(0.0, dt) * speed
            while self._z_frac >= 1.0:
                self._z_frac -= 1.0
                self._seed_horizon_row(bins)

        # Build ordered (rows, cols) heights: row 0 = nearest, row rows-1 = far horizon
        tail = self._rows - self._head
        self._ordered_h[:tail] = self._heights[self._head :]
        if self._head > 0:
            self._ordered_h[tail:] = self._heights[: self._head]

        # Populate preallocated (rows * cols, 3) camera-space vertices
        verts_view = self._verts_3d.reshape(self._rows, self._cols, 3)
        verts_view[:, :, 0] = self._x_coords[None, :]
        height_scale = 2.4
        verts_view[:, :, 1] = -1.65 + self._ordered_h * height_scale

        np.subtract(self._row_indices, np.float32(self._z_frac), out=self._z_rows)
        np.multiply(self._z_rows, np.float32(self._dz), out=self._z_rows)
        self._z_rows += np.float32(self._near_z)
        verts_view[:, :, 2] = self._z_rows[:, None]

        fov_scale = min(sub_w, sub_h) * 1.15
        center_y_frac = 0.32

        px, py, depth_norm, visible = project_points(
            self._verts_3d,
            sub_w=sub_w,
            sub_h=sub_h,
            fov_scale=fov_scale,
            near_z=self._near_z,
            far_z=self._far_z,
            aspect_y=1.0,
            center_y_frac=center_y_frac,
        )

        # Draw retro sun at the projected far horizon
        horizon_sy = int(round(sub_h * center_y_frac - (-1.65 * fov_scale / self._far_z)))
        self._draw_horizon_sun(sub_w, sub_h, horizon_sy, bass, lut)

        px_grid = px.reshape(self._rows, self._cols)
        py_grid = py.reshape(self._rows, self._cols)
        depth_grid = depth_norm.reshape(self._rows, self._cols)
        vis_grid = visible.reshape(self._rows, self._cols)

        # Draw back-to-front (far horizon -> near camera) via batched draw_lines
        bass_boost = np.float32(0.25 * min(1.0, max(0.0, bass)))
        treble_boost = np.float32(0.35 * min(1.0, max(0.0, treble)))
        bright = self._bright_grid
        np.multiply(depth_grid, np.float32(-0.70), out=bright)
        bright += np.float32(1.0)
        if bass_boost > 0.0:
            bright += bass_boost * (np.float32(1.0) - depth_grid)
        if treble_boost > 0.0:
            bright += treble_boost * self._ordered_h
        np.clip(bright, np.float32(0.12), np.float32(1.0), out=bright)
        bright *= np.float32(PALETTE_SIZE - 1)
        np.rint(bright, out=bright)
        np.copyto(self._fg_grid, bright, casting="unsafe")
        fg_grid = self._fg_grid

        # Batch all visible transverse edges (back-to-front: row rows-1 down to 0)
        if np.all(vis_grid):
            self._canvas.draw_lines(
                px_grid[::-1, :-1].ravel(),
                py_grid[::-1, :-1].ravel(),
                px_grid[::-1, 1:].ravel(),
                py_grid[::-1, 1:].ravel(),
                fg_grid[::-1, :-1].ravel(),
            )
            self._canvas.draw_lines(
                px_grid[:0:-1, :].ravel(),
                py_grid[:0:-1, :].ravel(),
                px_grid[-2::-1, :].ravel(),
                py_grid[-2::-1, :].ravel(),
                fg_grid[:0:-1, :].ravel(),
            )
        else:
            vis_t = vis_grid[::-1, :-1] & vis_grid[::-1, 1:]
            if np.any(vis_t):
                self._canvas.draw_lines(
                    px_grid[::-1, :-1][vis_t],
                    py_grid[::-1, :-1][vis_t],
                    px_grid[::-1, 1:][vis_t],
                    py_grid[::-1, 1:][vis_t],
                    fg_grid[::-1, :-1][vis_t],
                )
            clip_t = vis_grid[:, :-1] ^ vis_grid[:, 1:]
            if np.any(clip_t):
                for r, c in np.argwhere(clip_t):
                    idx0 = int(r) * self._cols + int(c)
                    seg = project_clipped_segment(
                        self._verts_3d[idx0],
                        self._verts_3d[idx0 + 1],
                        sub_w=sub_w,
                        sub_h=sub_h,
                        fov_scale=fov_scale,
                        near_z=self._near_z,
                        center_y_frac=center_y_frac,
                    )
                    if seg is not None:
                        self._canvas.draw_line(*seg, int(fg_grid[r, c]))

            # Batch all visible longitudinal edges (back-to-front: row rows-1 down to 1)
            vis_l = vis_grid[:0:-1, :] & vis_grid[-2::-1, :]
            if np.any(vis_l):
                self._canvas.draw_lines(
                    px_grid[:0:-1, :][vis_l],
                    py_grid[:0:-1, :][vis_l],
                    px_grid[-2::-1, :][vis_l],
                    py_grid[-2::-1, :][vis_l],
                    fg_grid[:0:-1, :][vis_l],
                )
            clip_l = vis_grid[1:, :] ^ vis_grid[:-1, :]
            if np.any(clip_l):
                for r_off, c in np.argwhere(clip_l):
                    r = int(r_off) + 1
                    idx0 = r * self._cols + int(c)
                    idx_prev = (r - 1) * self._cols + int(c)
                    seg = project_clipped_segment(
                        self._verts_3d[idx0],
                        self._verts_3d[idx_prev],
                        sub_w=sub_w,
                        sub_h=sub_h,
                        fov_scale=fov_scale,
                        near_z=self._near_z,
                        center_y_frac=center_y_frac,
                    )
                    if seg is not None:
                        self._canvas.draw_line(*seg, int(fg_grid[r, c]))

        self._canvas.blit_to(grid, row_offset=row_offset)
