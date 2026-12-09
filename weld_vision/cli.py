from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .calibration import calibrate_tcp_translation, make_tool_transform
from .geometry import inverse_transform
from .seam import extract_fillet_seam
from .structured_light import triangulate_stripe
from .trajectory import resample_polyline, torch_poses_for_fillet


def _json_config(path: str | None) -> dict:
    if path is None:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str, data: object) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def command_triangulate(args: argparse.Namespace) -> None:
    with np.load(args.input) as data:
        pixels = data["pixels_uv"]
        K = data["camera_matrix"]
        distortion = data["distortion"] if "distortion" in data else np.zeros(5)
        laser_plane = data["laser_plane"]
        points = triangulate_stripe(pixels, K, distortion, laser_plane)
    np.savez_compressed(args.output, points_S=points)
    print(f"wrote {len(points)} sensor-frame points to {args.output}")


def command_plan_fillet(args: argparse.Namespace) -> None:
    with np.load(args.input) as data:
        p1 = data["plate_1_points_W"]
        p2 = data["plate_2_points_W"]
        if "normal_1_hint_W" not in data or "normal_2_hint_W" not in data:
            raise ValueError("NPZ must include outward normal hints for both plate surfaces")
        if "path_direction_hint_W" not in data:
            raise ValueError("NPZ must include path_direction_hint_W to define the weld travel direction")
        n1_hint = data["normal_1_hint_W"]
        n2_hint = data["normal_2_hint_W"]
        path_direction_hint = data["path_direction_hint_W"]
    seam, fit = extract_fillet_seam(
        p1,
        p2,
        plane_distance_threshold=args.plane_threshold,
        samples=args.initial_samples,
        normal_1_hint=n1_hint,
        normal_2_hint=n2_hint,
        direction_hint=path_direction_hint,
    )
    seam = resample_polyline(seam, args.spacing)
    poses_W_T = torch_poses_for_fillet(
        seam,
        fit.plane_1.normal,
        fit.plane_2.normal,
        work_angle_rad=np.deg2rad(args.work_angle_deg),
        travel_angle_rad=np.deg2rad(args.travel_angle_deg),
    )
    calibration = _json_config(args.calibration)
    T_B_W = np.asarray(calibration["T_B_W"], dtype=float) if "T_B_W" in calibration else None
    T_E_T = np.asarray(calibration["T_E_T"], dtype=float) if "T_E_T" in calibration else None
    poses_B_T = np.einsum("ij,njk->nik", T_B_W, poses_W_T) if T_B_W is not None else None
    poses_B_E = (
        np.einsum("nij,jk->nik", poses_B_T, inverse_transform(T_E_T))
        if poses_B_T is not None and T_E_T is not None
        else None
    )
    records = []
    for index, (point_W, T_W_T) in enumerate(zip(seam, poses_W_T)):
        record = {"index": index, "point_W": point_W.tolist(), "T_W_T": T_W_T.tolist()}
        if poses_B_T is not None:
            record["T_B_T"] = poses_B_T[index].tolist()
        if poses_B_E is not None:
            record["T_B_E"] = poses_B_E[index].tolist()
        records.append(record)
    result = {
        "frame_convention": "T_A_B maps B coordinates into A",
        "units": args.units,
        "seam_fit_rms": [fit.plane_1.rms, fit.plane_2.rms],
        "waypoints": records,
        "note": "T_B_T/T_B_E are included only when corresponding calibration transforms are supplied. Connect robot-specific IK/collision checks before motion.",
    }
    if T_B_W is not None:
        result["T_B_W"] = T_B_W.tolist()
    if T_E_T is not None:
        result["T_E_T"] = T_E_T.tolist()
    _write_json(args.output, result)
    print(f"wrote {len(records)} torch-pose waypoints to {args.output}")


def command_calibrate_tcp(args: argparse.Namespace) -> None:
    with np.load(args.input) as data:
        poses = data["T_B_E_samples"]
        z_axis = data["wire_axis_E"]
        x_reference = data["x_reference_E"]
    tcp_E, pivot_B, rms = calibrate_tcp_translation(poses)
    T_E_T = make_tool_transform(tcp_E, z_axis, x_reference)
    _write_json(
        args.output,
        {"T_E_T": T_E_T.tolist(), "tcp_E": tcp_E.tolist(), "pivot_B": pivot_B.tolist(), "rms": rms},
    )
    print(f"wrote T_E_T; pivot-fit RMS is {rms:.6g} input units")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="weld-vision", description="Structured-light weld planning prototype")
    commands = parser.add_subparsers(dest="command", required=True)

    triangulate = commands.add_parser("triangulate", help="undistort stripe pixels and triangulate points")
    triangulate.add_argument("input", help="NPZ: pixels_uv, camera_matrix, laser_plane, optional distortion")
    triangulate.add_argument("--output", default="points_sensor.npz")
    triangulate.set_defaults(func=command_triangulate)

    plan = commands.add_parser("plan-fillet", help="fit two plate planes and export fillet torch poses")
    plan.add_argument("input", help="NPZ: two plate clouds, outward normal hints, path direction hint")
    plan.add_argument("--output", default="weld_waypoints.json")
    plan.add_argument("--calibration", help="JSON with calibrated T_B_W and optionally T_E_T")
    plan.add_argument("--plane-threshold", type=float, default=0.5, help="RANSAC distance threshold")
    plan.add_argument("--initial-samples", type=int, default=200)
    plan.add_argument("--spacing", type=float, default=2.0, help="waypoint spacing in input units")
    plan.add_argument("--work-angle-deg", type=float, default=0.0)
    plan.add_argument("--travel-angle-deg", type=float, default=0.0)
    plan.add_argument("--units", choices=("mm", "m"), default="mm")
    plan.set_defaults(func=command_plan_fillet)

    tcp = commands.add_parser("calibrate-tcp", help="pivot-calibrate TCP translation and build T_E_T")
    tcp.add_argument("input", help="NPZ: T_B_E_samples, wire_axis_E, x_reference_E")
    tcp.add_argument("--output", default="tcp_calibration.json")
    tcp.set_defaults(func=command_calibrate_tcp)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
