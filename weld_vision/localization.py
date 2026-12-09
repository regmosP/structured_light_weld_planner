from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import make_transform, normalize, validate_transform


@dataclass(frozen=True)
class PlaneFit:
    normal: np.ndarray
    offset: float
    inlier_indices: np.ndarray
    rms: float

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points, dtype=float) @ self.normal + self.offset


def fit_plane_svd(points: np.ndarray, *, normal_hint: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("at least three points with shape (N, 3) are required")
    center = points.mean(axis=0)
    _, singular, vh = np.linalg.svd(points - center, full_matrices=False)
    if len(singular) < 3 or singular[1] < 1e-10:
        raise ValueError("points do not define a plane")
    normal = normalize(vh[-1])
    if normal_hint is not None and np.dot(normal, normalize(normal_hint)) < 0:
        normal = -normal
    offset = -float(np.dot(normal, center))
    rms = float(np.sqrt(np.mean((points @ normal + offset) ** 2)))
    return normal, offset, rms


def ransac_plane(
    points: np.ndarray,
    *,
    distance_threshold: float,
    iterations: int = 500,
    min_inliers: int = 30,
    normal_hint: np.ndarray | None = None,
    seed: int = 0,
) -> PlaneFit:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("points must have shape (N, 3), N >= 3")
    if distance_threshold <= 0 or iterations <= 0:
        raise ValueError("distance_threshold and iterations must be positive")
    rng = np.random.default_rng(seed)
    best = np.empty(0, dtype=int)
    for _ in range(iterations):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm
        offset = -float(np.dot(normal, sample[0]))
        inliers = np.flatnonzero(np.abs(points @ normal + offset) <= distance_threshold)
        if len(inliers) > len(best):
            best = inliers
    if len(best) < min_inliers:
        raise ValueError(f"RANSAC found only {len(best)} plane inliers; need {min_inliers}")
    normal, offset, rms = fit_plane_svd(points[best], normal_hint=normal_hint)
    distances = np.abs(points @ normal + offset)
    best = np.flatnonzero(distances <= distance_threshold)
    if len(best) < min_inliers:
        raise ValueError("refined plane fit has too few inliers")
    normal, offset, rms = fit_plane_svd(points[best], normal_hint=normal_hint)
    return PlaneFit(normal, offset, best, rms)


def dynamic_workpiece_transform(
    datum_plane_points_B: np.ndarray,
    datum_origin_B: np.ndarray,
    x_datum_direction_B: np.ndarray,
    *,
    z_direction_hint_B: np.ndarray,
    distance_threshold: float = 0.5,
    iterations: int = 500,
    min_inliers: int = 30,
) -> tuple[np.ndarray, PlaneFit]:
    plane = ransac_plane(
        datum_plane_points_B,
        distance_threshold=distance_threshold,
        iterations=iterations,
        min_inliers=min_inliers,
        normal_hint=z_direction_hint_B,
    )
    z_axis = normalize(plane.normal)
    x_raw = np.asarray(x_datum_direction_B, dtype=float).reshape(3)
    x_axis = x_raw - np.dot(x_raw, z_axis) * z_axis
    x_axis = normalize(x_axis)
    y_axis = normalize(np.cross(z_axis, x_axis))
    x_axis = normalize(np.cross(y_axis, z_axis))
    rotation_B_W = np.column_stack((x_axis, y_axis, z_axis))
    return make_transform(rotation_B_W, datum_origin_B), plane


def fixed_fixture_transform(T_B_W: np.ndarray) -> np.ndarray:
    return validate_transform(T_B_W).copy()
