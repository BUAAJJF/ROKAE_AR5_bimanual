#!/usr/bin/env python3
"""Import the official Siemens NX STEP stand into meter-scale Robot-frame STLs.

Transform applied:
  T_cad_to_robot = Rz(-pi/2) @ Tz(-min_z)
So:
  - Caster wheel bottom sits at z = 0.0000 m.
  - CAD +Y -> Robot +X (Front workspace side).
  - CAD -Y (controller cabinet door) -> Robot -X (Back side).
  - CAD -X -> Robot +Y (Left arm counterbore at y = +0.015 m).
  - CAD +X -> Robot -Y (Right arm counterbore at y = -0.015 m).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
STEP_PATH = REPO_ROOT / "assets" / "cad" / "rokae_ar5_stand.stp"
OUT_DIR = REPO_ROOT / "assets" / "meshes" / "stand"

TOL_LINEAR_MM = 0.3
TOL_ANGULAR_RAD = 0.4


def _classify_node(node_name: str) -> str | None:
    if "螺钉" in node_name:
        return None
    if "脚杯脚轮" in node_name:
        return "stand_casters"
    if "LS56-J0-207-1" in node_name or "LS56-J0-208-1" in node_name:
        return "stand_xbase"
    if any(
        code in node_name
        for code in (
            "LS56-J0-205-1",
            "LS56-J0-206-1",
            "LS56-J0-209-1",
            "LS56-J0-204-1",
            "LS56-J0-203-1",
            "LS56-J0-202-1",
        )
    ):
        return "stand_column"
    if "LS56-J0-201-1" in node_name:
        return "stand_t_mount"
    raise ValueError(f"Unclassified STEP assembly node: {node_name!r}")


def main() -> None:
    if not STEP_PATH.is_file():
        raise FileNotFoundError(f"Missing STEP CAD file: {STEP_PATH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    scene = trimesh.load(
        STEP_PATH,
        force="scene",
        tol_linear=TOL_LINEAR_MM,
        tol_angular=TOL_ANGULAR_RAD,
    )
    z_shift = float(-scene.bounds[0, 2])
    rz = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [0.0, 0.0, 1.0])
    tz = trimesh.transformations.translation_matrix([0.0, 0.0, z_shift])
    t_cad_to_robot = rz @ tz

    buckets: dict[str, list[trimesh.Trimesh]] = {
        "stand_casters": [],
        "stand_xbase": [],
        "stand_column": [],
        "stand_t_mount": [],
    }
    skipped_fasteners = 0
    for node_name in scene.graph.nodes_geometry:
        bucket = _classify_node(node_name)
        if bucket is None:
            skipped_fasteners += 1
            continue
        mat, geom_name = scene.graph[node_name]
        mesh = scene.geometry[geom_name].copy()
        mesh.apply_transform(t_cad_to_robot @ mat)
        buckets[bucket].append(mesh)

    overall_min = np.array([np.inf, np.inf, np.inf])
    overall_max = np.array([-np.inf, -np.inf, -np.inf])
    print(f"Imported {STEP_PATH.name} (z_shift=+{z_shift:.6f} m, skipped {skipped_fasteners} fasteners)")
    for name, parts in buckets.items():
        if not parts:
            raise RuntimeError(f"Bucket {name!r} is empty!")
        combined = trimesh.util.concatenate(parts)
        combined.process(validate=True)
        out_path = OUT_DIR / f"{name}.stl"
        combined.export(out_path)
        size_kb = out_path.stat().st_size / 1024.0
        overall_min = np.minimum(overall_min, combined.bounds[0])
        overall_max = np.maximum(overall_max, combined.bounds[1])
        print(
            f"  {out_path.name:18s}: parts={len(parts):2d}, faces={len(combined.faces):6d}, "
            f"size={size_kb:7.1f} KiB, z=[{combined.bounds[0, 2]:.4f}, {combined.bounds[1, 2]:.4f}]"
        )
    print(f"Overall bounds: min={np.round(overall_min, 4)}, max={np.round(overall_max, 4)}")
    assert abs(overall_min[2]) < 1e-4, f"Expected z_min ~ 0.0, got {overall_min[2]}"
    assert abs(overall_max[2] - 1.4073) < 5e-4, f"Expected z_max ~ 1.4073, got {overall_max[2]}"


if __name__ == "__main__":
    main()
