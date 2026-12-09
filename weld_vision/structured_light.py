from __future__ import annotations

import numpy as np


def stripe_centers_centroid(
    grayscale_image: np.ndarray,
    *,
    axis: str = "rows",
    min_intensity: float = 40.0,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    image = np.asarray(grayscale_image, dtype=float)
    if image.ndim != 2:
        raise ValueError("grayscale_image must be a 2-D array")
    x0, y0 = 0, 0
    if roi is not None:
        x0, y0, width, height = (int(v) for v in roi)
        if width <= 0 or height <= 0:
            raise ValueError("ROI width and height must be positive")
        image = image[y0 : y0 + height, x0 : x0 + width]
    if axis not in ("rows", "columns"):
        raise ValueError("axis must be 'rows' or 'columns'")
    profiles = image if axis == "rows" else image.T
    centers = []
    for index, profile in enumerate(profiles):
        peak = float(np.max(profile))
        if peak < min_intensity:
            continue
        weights = np.clip(profile - max(min_intensity, 0.5 * peak), 0.0, None)
        total = float(weights.sum())
        if total <= 1e-12:
            continue
        coordinate = float(weights @ np.arange(len(profile)) / total)
        if axis == "rows":
            centers.append((coordinate + x0, index + y0))
        else:
            centers.append((index + x0, coordinate + y0))
    if not centers:
        return np.empty((0, 2), dtype=float)
    return np.asarray(centers, dtype=float)


def undistort_pixels(
    pixels_uv: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray | None = None,
    *,
    iterations: int = 12,
) -> np.ndarray:
    pixels = np.asarray(pixels_uv, dtype=float)
    K = np.asarray(camera_matrix, dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("pixels_uv must have shape (N, 2)")
    if K.shape != (3, 3):
        raise ValueError("camera_matrix must have shape (3, 3)")
    coeff = np.zeros(5) if distortion is None else np.asarray(distortion, dtype=float).reshape(-1)
    if coeff.size not in (4, 5):
        raise ValueError("distortion must contain k1,k2,p1,p2[,k3]")
    k1, k2, p1, p2 = coeff[:4]
    k3 = coeff[4] if coeff.size == 5 else 0.0

    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    normalized = homogeneous @ np.linalg.inv(K).T
    xd = normalized[:, 0] / normalized[:, 2]
    yd = normalized[:, 1] / normalized[:, 2]
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        if np.any(np.abs(radial) < 1e-12):
            raise ValueError("distortion model became singular")
        x = (xd - dx) / radial
        y = (yd - dy) / radial

    ideal = np.column_stack((x, y, np.ones_like(x))) @ K.T
    return ideal[:, :2] / ideal[:, 2:3]


def triangulate_stripe(
    pixels_uv: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray | None,
    laser_plane: np.ndarray,
    *,
    parallel_epsilon: float = 1e-9,
) -> np.ndarray:
    K = np.asarray(camera_matrix, dtype=float)
    plane = np.asarray(laser_plane, dtype=float).reshape(4)
    n, d = plane[:3], float(plane[3])
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("laser-plane normal must be nonzero")
    ideal = undistort_pixels(pixels_uv, K, distortion)
    pix = np.column_stack((ideal, np.ones(len(ideal))))
    rays = pix @ np.linalg.inv(K).T
    denom = rays @ n
    if np.any(np.abs(denom) < parallel_epsilon):
        raise ValueError("one or more camera rays are parallel to the laser plane")
    scale = -d / denom
    if np.any(scale <= 0):
        raise ValueError("laser-plane intersection lies behind the camera")
    return rays * scale[:, None]
