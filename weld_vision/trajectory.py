from __future__ import annotations

import numpy as np

from .geometry import frame_from_tangent_and_axis, make_transform, normalize, rodrigues


def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("points must have shape (N, 3), N >= 2")
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-10]
    points = points[keep]
    if len(points) < 2:
        raise ValueError("polyline has zero length")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    targets = np.arange(0.0, cumulative[-1], spacing)
    if len(targets) == 0 or cumulative[-1] - targets[-1] > 1e-8:
        targets = np.r_[targets, cumulative[-1]]
    return np.column_stack([np.interp(targets, cumulative, points[:, axis]) for axis in range(3)])


def _tangents(points: np.ndarray) -> np.ndarray:
    tangents = np.empty_like(points)
    tangents[0] = points[1] - points[0]
    tangents[-1] = points[-1] - points[-2]
    if len(points) > 2:
        tangents[1:-1] = points[2:] - points[:-2]
    return np.vstack([normalize(t) for t in tangents])


def torch_poses_for_fillet(
    seam_points_W: np.ndarray,
    normal_1_W: np.ndarray,
    normal_2_W: np.ndarray,
    *,
    work_angle_rad: float = 0.0,
    travel_angle_rad: float = 0.0,
) -> np.ndarray:
    points = np.asarray(seam_points_W, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("seam_points_W must have shape (N, 3), N >= 2")
    n1, n2 = normalize(normal_1_W), normalize(normal_2_W)
    bisector = normalize(n1 + n2)
    tangents = _tangents(points)
    poses = []
    for point, tangent in zip(points, tangents):
        lateral = normalize(np.cross(tangent, bisector))
        R_work = rodrigues(tangent, work_angle_rad)
        z1 = R_work @ (-bisector)
        lateral_1 = R_work @ lateral
        z_axis = rodrigues(lateral_1, travel_angle_rad) @ z1
        rotation = frame_from_tangent_and_axis(tangent, z_axis)
        poses.append(make_transform(rotation, point))
    return np.stack(poses)


def transform_pose_sequence(T_A_B: np.ndarray, poses_B_T: np.ndarray) -> np.ndarray:
    T_A_B = np.asarray(T_A_B, dtype=float)
    poses = np.asarray(poses_B_T, dtype=float)
    if T_A_B.shape != (4, 4) or poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("expected a (4,4) transform and an (N,4,4) pose sequence")
    return np.einsum("ij,njk->nik", T_A_B, poses)
