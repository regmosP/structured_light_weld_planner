from __future__ import annotations

import numpy as np

from .geometry import inverse_transform, transform_points
from .structured_light import triangulate_stripe


def reconstruct_scans_in_base(
    stripe_pixels_by_scan: list[np.ndarray],
    T_B_E_by_scan: np.ndarray,
    T_E_S: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    laser_plane_S: np.ndarray,
) -> np.ndarray:
    poses = np.asarray(T_B_E_by_scan, dtype=float)
    if poses.shape != (len(stripe_pixels_by_scan), 4, 4):
        raise ValueError("one synchronized T_B_E pose is required for each scan")
    T_E_S = np.asarray(T_E_S, dtype=float)
    clouds_B = []
    for pixels, T_B_E in zip(stripe_pixels_by_scan, poses):
        points_S = triangulate_stripe(pixels, camera_matrix, distortion, laser_plane_S)
        T_B_S = T_B_E @ T_E_S
        clouds_B.append(transform_points(T_B_S, points_S))
    if not clouds_B:
        return np.empty((0, 3), dtype=float)
    return np.vstack(clouds_B)


def express_points_in_workpiece(points_B: np.ndarray, T_B_W: np.ndarray) -> np.ndarray:
    return transform_points(inverse_transform(T_B_W), points_B)
