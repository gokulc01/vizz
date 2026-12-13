"""Shared vectorized 3D rotation, perspective projection, and near-plane clipping."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def rotation_matrix_xyz(ax: float, ay: float, az: float) -> NDArray[np.float32]:
    """Return a 3x3 Euler rotation matrix (Rz @ Ry @ Rx) in float32."""
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


def project_points(
    points: NDArray[np.float32],
    *,
    sub_w: int,
    sub_h: int,
    fov_scale: float,
    near_z: float = 0.35,
    far_z: float = 12.0,
    aspect_y: float = 1.0,
    center_y_frac: float = 0.5,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.bool_],
]:
    """Project (N, 3) camera-space points (X right, Y up, Z forward) onto Braille pixels.

    Returns ``(px, py, depth_norm, visible)`` where ``depth_norm`` is in [0.0, 1.0]
    (0.0 = near, 1.0 = far) for distance fog, and ``visible`` marks ``z > near_z``.
    """
    z = points[:, 2]
    visible = z > near_z
    safe_z = np.maximum(near_z, z)
    inv_z = np.float32(fov_scale) / safe_z

    half_w = sub_w * 0.5
    center_y = sub_h * center_y_frac

    px = np.rint(half_w + points[:, 0] * inv_z).astype(np.int32)
    py = np.rint(center_y - points[:, 1] * inv_z * aspect_y).astype(np.int32)

    span = max(1e-4, far_z - near_z)
    depth_norm = np.clip((safe_z - near_z) / span, 0.0, 1.0).astype(np.float32)
    return px, py, depth_norm, visible


def project_clipped_segment(
    p0: NDArray[np.float32],
    p1: NDArray[np.float32],
    *,
    sub_w: int,
    sub_h: int,
    fov_scale: float,
    near_z: float = 0.35,
    aspect_y: float = 1.0,
    center_y_frac: float = 0.5,
) -> tuple[int, int, int, int] | None:
    """Clip a 3D camera-space segment against ``z >= near_z`` and project to 2D."""
    z0 = float(p0[2])
    z1 = float(p1[2])
    if z0 <= near_z and z1 <= near_z:
        return None

    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])

    if z0 <= near_z:
        t = (near_z - z0) / max(1e-6, z1 - z0)
        x0 = x0 + (x1 - x0) * t
        y0 = y0 + (y1 - y0) * t
        z0 = near_z
    elif z1 <= near_z:
        t = (near_z - z1) / max(1e-6, z0 - z1)
        x1 = x1 + (x0 - x1) * t
        y1 = y1 + (y0 - y1) * t
        z1 = near_z

    half_w = sub_w * 0.5
    center_y = sub_h * center_y_frac
    inv0 = fov_scale / z0
    inv1 = fov_scale / z1

    sx0 = int(round(half_w + x0 * inv0))
    sy0 = int(round(center_y - y0 * inv0 * aspect_y))
    sx1 = int(round(half_w + x1 * inv1))
    sy1 = int(round(center_y - y1 * inv1 * aspect_y))
    return sx0, sy0, sx1, sy1
