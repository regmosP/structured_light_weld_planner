from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import normalize
from .localization import PlaneFit, ransac_plane


@dataclass(frozen=True)
class SeamLine:
    point: np.ndarray
    direction: np.ndarray
    start: np.ndarray
    end: np.ndarray
    plane_1: PlaneFit
    plane_2: PlaneFit


def plane_intersection(
    normal_1: np.ndarray,
    offset_1: float,
    normal_2: np.ndarray,
    offset_2: float,
    *,
    parallel_epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    n1, n2 = normalize(normal_1), normalize(normal_2)
    direction = np.cross(n1, n2)
    if np.linalg.norm(direction) < parallel_epsilon:
        raise ValueError("plate planes are parallel or too close to parallel")
    direction = normalize(direction)
    A = np.vstack((n1, n2, direction))
    rhs = np.array([-offset_1, -offset_2, 0.0])
    point = np.linalg.solve(A, rhs)
    return point, direction


def extract_fillet_seam(
    plate_1_points: np.ndarray,
    plate_2_points: np.ndarray,
    *,
    plane_distance_threshold: float = 0.5,
    min_points: int = 20,
    samples: int = 100,
    normal_1_hint: np.ndarray | None = None,
    normal_2_hint: np.ndarray | None = None,
    direction_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, SeamLine]:
    p1 = np.asarray(plate_1_points, dtype=float)
    p2 = np.asarray(plate_2_points, dtype=float)
    fit1 = ransac_plane(
        p1,
        distance_threshold=plane_distance_threshold,
        min_inliers=min_points,
        normal_hint=normal_1_hint,
        seed=1,
    )
    fit2 = ransac_plane(
        p2,
        distance_threshold=plane_distance_threshold,
        min_inliers=min_points,
        normal_hint=normal_2_hint,
        seed=2,
    )
    n1, d1 = fit1.normal, fit1.offset
    n2, d2 = fit2.normal, fit2.offset
    line_point, direction = plane_intersection(n1, d1, n2, d2)
    if direction_hint is not None and np.dot(direction, normalize(direction_hint)) < 0:
        direction = -direction

    support_1 = p1[fit1.inlier_indices]
    support_2 = p2[fit2.inlier_indices]
    s1 = (support_1 - line_point) @ direction
    s2 = (support_2 - line_point) @ direction
    lower = max(float(s1.min()), float(s2.min()))
    upper = min(float(s1.max()), float(s2.max()))
    if upper <= lower:
        raise ValueError("the two plate clouds have no shared support along the seam")
    if samples < 2:
        raise ValueError("samples must be at least 2")
    parameters = np.linspace(lower, upper, samples)
    path = line_point[None, :] + parameters[:, None] * direction[None, :]
    seam = SeamLine(path[0], direction, path[0], path[-1], fit1, fit2)
    return path, seam
