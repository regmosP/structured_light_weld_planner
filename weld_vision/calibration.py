from __future__ import annotations

import numpy as np

from .geometry import make_transform, normalize


def calibrate_tcp_translation(T_B_E_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    poses = np.asarray(T_B_E_samples, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 4:
        raise ValueError("at least four end-effector poses of shape (4,4) are required")
    A_blocks, b_blocks = [], []
    for pose in poses:
        R = pose[:3, :3]
        p = pose[:3, 3]
        A_blocks.append(np.column_stack((R, -np.eye(3))))
        b_blocks.append(-p)
    A = np.vstack(A_blocks)
    b = np.concatenate(b_blocks)
    solution, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 6:
        raise ValueError("TCP poses are poorly conditioned; vary the end-effector orientation more")
    tcp_E, pivot_B = solution[:3], solution[3:]
    residuals = np.array([pose[:3, :3] @ tcp_E + pose[:3, 3] - pivot_B for pose in poses])
    rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    return tcp_E, pivot_B, rms


def make_tool_transform(t_E_TCP: np.ndarray, z_axis_E: np.ndarray, x_reference_E: np.ndarray) -> np.ndarray:
    z = normalize(z_axis_E)
    x = np.asarray(x_reference_E, dtype=float).reshape(3)
    x = x - np.dot(x, z) * z
    x = normalize(x)
    y = normalize(np.cross(z, x))
    x = normalize(np.cross(y, z))
    return make_transform(np.column_stack((x, y, z)), t_E_TCP)
