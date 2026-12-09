from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .geometry import inverse_transform, rotation_z


IKFunction = Callable[[np.ndarray], Sequence[np.ndarray]]
LocalCostFunction = Callable[[np.ndarray, np.ndarray], float]
ValidityFunction = Callable[[np.ndarray, np.ndarray], bool]


@dataclass(frozen=True)
class PlannedPoint:
    roll_rad: float
    joints: np.ndarray
    T_B_E: np.ndarray
    cost: float


def optimize_roll_sequence(
    poses_B_T: np.ndarray,
    T_E_T: np.ndarray,
    q_start: np.ndarray,
    inverse_kinematics: IKFunction,
    *,
    roll_candidates_rad: np.ndarray | None = None,
    initial_roll_rad: float = 0.0,
    max_roll_step_rad: float = np.deg2rad(10.0),
    max_joint_step: float | None = None,
    roll_smooth_weight: float = 1.0,
    joint_smooth_weight: float = 1.0,
    local_cost: LocalCostFunction | None = None,
    valid: ValidityFunction | None = None,
) -> list[PlannedPoint]:
    poses = np.asarray(poses_B_T, dtype=float)
    T_E_T = np.asarray(T_E_T, dtype=float)
    q_start = np.asarray(q_start, dtype=float).reshape(-1)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0:
        raise ValueError("poses_B_T must have shape (N,4,4), N >= 1")
    if T_E_T.shape != (4, 4):
        raise ValueError("T_E_T must have shape (4,4)")
    if roll_candidates_rad is None:
        roll_candidates_rad = np.deg2rad(np.arange(-45.0, 45.1, 5.0))
    rolls = np.asarray(roll_candidates_rad, dtype=float).reshape(-1)
    if len(rolls) == 0:
        raise ValueError("at least one roll candidate is required")
    if max_roll_step_rad <= 0:
        raise ValueError("max_roll_step_rad must be positive")
    local_cost = local_cost or (lambda q, pose: 0.0)
    valid = valid or (lambda q, pose: True)
    T_T_E = inverse_transform(T_E_T)

    layers: list[list[tuple[float, np.ndarray, np.ndarray, float]]] = []
    for T_B_T in poses:
        layer = []
        for roll in rolls:
            T_B_T_roll = T_B_T.copy()
            T_B_T_roll[:3, :3] = T_B_T[:3, :3] @ rotation_z(float(roll))
            T_B_E = T_B_T_roll @ T_T_E
            for q in inverse_kinematics(T_B_E):
                q = np.asarray(q, dtype=float).reshape(-1)
                if q.shape != q_start.shape or not np.all(np.isfinite(q)):
                    continue
                if not valid(q, T_B_E):
                    continue
                cost = float(local_cost(q, T_B_E))
                if np.isfinite(cost):
                    layer.append((float(roll), q, T_B_E, cost))
        if not layer:
            raise RuntimeError("no valid inverse-kinematics candidate for a path point")
        layers.append(layer)

    previous_costs: list[float] = []
    backpointers: list[list[int]] = []
    first_back = [-1] * len(layers[0])
    for i, (roll, q, _, local) in enumerate(layers[0]):
        roll_delta = abs(roll - initial_roll_rad)
        joint_delta = np.linalg.norm(q - q_start)
        if roll_delta > max_roll_step_rad:
            previous_costs.append(np.inf)
        elif max_joint_step is not None and np.max(np.abs(q - q_start)) > max_joint_step:
            previous_costs.append(np.inf)
        else:
            previous_costs.append(
                local + roll_smooth_weight * roll_delta**2 + joint_smooth_weight * joint_delta**2
            )
    backpointers.append(first_back)

    for k in range(1, len(layers)):
        current_costs = [np.inf] * len(layers[k])
        current_back = [-1] * len(layers[k])
        for i, (roll, q, _, local) in enumerate(layers[k]):
            for j, (prev_roll, prev_q, _, _) in enumerate(layers[k - 1]):
                if not np.isfinite(previous_costs[j]):
                    continue
                roll_delta = abs(roll - prev_roll)
                if roll_delta > max_roll_step_rad:
                    continue
                joint_delta = q - prev_q
                if max_joint_step is not None and np.max(np.abs(joint_delta)) > max_joint_step:
                    continue
                cost = (
                    previous_costs[j]
                    + local
                    + roll_smooth_weight * roll_delta**2
                    + joint_smooth_weight * float(joint_delta @ joint_delta)
                )
                if cost < current_costs[i]:
                    current_costs[i] = cost
                    current_back[i] = j
        if all(not np.isfinite(cost) for cost in current_costs):
            raise RuntimeError(f"continuity limits leave no valid transition at path index {k}")
        previous_costs = current_costs
        backpointers.append(current_back)

    index = int(np.argmin(previous_costs))
    selected = [index]
    for k in range(len(layers) - 1, 0, -1):
        index = backpointers[k][index]
        selected.append(index)
    selected.reverse()
    result = []
    for k, index in enumerate(selected):
        roll, q, T_B_E, local = layers[k][index]
        result.append(PlannedPoint(roll, q.copy(), T_B_E.copy(), local))
    return result


def poses_to_jsonable(poses: np.ndarray) -> list[dict[str, list[list[float]] | list[float]]]:
    return [
        {"position": pose[:3, 3].tolist(), "rotation_matrix": pose[:3, :3].tolist()}
        for pose in np.asarray(poses, dtype=float)
    ]
