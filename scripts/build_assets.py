#!/usr/bin/env python3
"""Deterministic single-source-of-truth generator for ROKAE AR5 bimanual assets.

Reads:
  - config/stand_params.yaml
  - assets/urdf/_upstream_reference/AR5-5_07{L,R}-W4C4A2.urdf.xacro
  - assets/urdf/_upstream_reference/xMateAR5{L,R}.srdf

Writes:
  - assets/meshes/stand/{stand_xbase,stand_column,stand_t_mount}.stl
  - assets/urdf/{rokae_ar5_left,rokae_ar5_right,rokae_ar5_bimanual}.urdf
  - assets/mjcf/{assets,rokae_ar5_left,rokae_ar5_right,rokae_ar5_bimanual,scene_bimanual}.xml
  - ros2/rokae_ar5_bimanual_description/...
  - ros2/rokae_ar5_bimanual_moveit_config/...
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "stand_params.yaml"
UPSTREAM_DIR = REPO_ROOT / "assets" / "urdf" / "_upstream_reference"
MESH_DIR = REPO_ROOT / "assets" / "meshes"
STAND_MESH_DIR = MESH_DIR / "stand"
URDF_DIR = REPO_ROOT / "assets" / "urdf"
MJCF_DIR = REPO_ROOT / "assets" / "mjcf"
ROS2_DESC_DIR = REPO_ROOT / "ros2" / "rokae_ar5_bimanual_description"
ROS2_MOVEIT_DIR = REPO_ROOT / "ros2" / "rokae_ar5_bimanual_moveit_config"

ARM_BASE_MASS = 0.80  # kg fixed shoulder housing mass (unmodeled in upstream URDF)
ARM_BASE_INERTIA = (0.0018, 0.0018, 0.0022, 0.0, 0.0, 0.0)  # ixx, iyy, izz, ixy, ixz, iyz


@dataclass
class LinkSpec:
    suffix: str  # "base" or "link1".."link7"
    clean_suffix: str  # "arm_base" or "link_1".."link_7"
    mesh_file: str  # relative to assets/meshes/
    mass: float
    com: tuple[float, float, float]
    # URDF inertia attributes: ixx, ixy, ixz, iyy, iyz, izz
    inertia_urdf: tuple[float, float, float, float, float, float]


@dataclass
class JointSpec:
    index: int
    parent_clean: str
    child_clean: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float
    effort: float
    velocity: float


@dataclass
class ArmSpec:
    side: str
    upstream_model: str
    links: dict[str, LinkSpec]
    joints: list[JointSpec]
    srdf_disabled_pairs: list[tuple[str, str, str]]


def _parse_vec3(text: str | None) -> tuple[float, float, float]:
    if not text:
        return (0.0, 0.0, 0.0)
    vals = [float(v) for v in text.split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 floats, got: {text!r}")
    return (vals[0], vals[1], vals[2])


def _fmt(vals: Any, precision: int = 8) -> str:
    return " ".join(f"{float(v):.{precision}g}" for v in vals)


def _rpy_to_mj_quat(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Convert URDF extrinsic XYZ (roll, pitch, yaw) to MuJoCo quat (w, x, y, z)."""
    q_xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _validate_inertia(
    name: str,
    mass: float,
    inertia_urdf: tuple[float, float, float, float, float, float],
) -> None:
    ixx, ixy, ixz, iyy, iyz, izz = inertia_urdf
    mat = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=np.float64,
    )
    eigs = np.linalg.eigvalsh(mat)
    if mass <= 0.0 or np.any(eigs <= 0.0) or (eigs[0] + eigs[1] < eigs[2] - 1e-12):
        raise ValueError(f"Invalid inertia for {name}: mass={mass}, eigs={eigs}")


def _urdf_to_mj_fullinertia(
    inertia_urdf: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Convert URDF (ixx, ixy, ixz, iyy, iyz, izz) to MuJoCo (ixx, iyy, izz, ixy, ixz, iyz)."""
    ixx, ixy, ixz, iyy, iyz, izz = inertia_urdf
    return (ixx, iyy, izz, ixy, ixz, iyz)


def _box_inertia(mass: float, sx: float, sy: float, sz: float) -> tuple[float, float, float]:
    return (
        mass * (sy * sy + sz * sz) / 12.0,
        mass * (sx * sx + sz * sz) / 12.0,
        mass * (sx * sx + sy * sy) / 12.0,
    )


def _cyl_inertia(mass: float, r: float, h: float) -> tuple[float, float, float]:
    i_xy = mass * (3.0 * r * r + h * h) / 12.0
    i_z = 0.5 * mass * r * r
    return (i_xy, i_xy, i_z)


def _clean_link_name(upstream_model: str, raw_name: str) -> str:
    prefix = f"{upstream_model}_"
    if not raw_name.startswith(prefix):
        raise ValueError(f"Unexpected link name {raw_name!r} for model {upstream_model!r}")
    suffix = raw_name[len(prefix) :]
    if suffix == "base":
        return "arm_base"
    if suffix.startswith("link") and suffix[4:].isdigit():
        return f"link_{suffix[4:]}"
    return suffix


def parse_upstream_arm(side: str, upstream_model: str) -> ArmSpec:
    urdf_path = UPSTREAM_DIR / f"{upstream_model}.urdf.xacro"
    srdf_name = "xMateAR5L.srdf" if side == "left" else "xMateAR5R.srdf"
    srdf_path = UPSTREAM_DIR / srdf_name

    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    links: dict[str, LinkSpec] = {}
    for lk in root.findall("link"):
        raw = lk.attrib["name"]
        if raw == "world" or raw.endswith("_tcp"):
            continue
        clean = _clean_link_name(upstream_model, raw)
        suffix = raw[len(upstream_model) + 1 :]
        mesh_file = f"{upstream_model}/{upstream_model}_{suffix}.stl"
        if not (MESH_DIR / mesh_file).is_file():
            raise FileNotFoundError(f"Missing STL mesh: {MESH_DIR / mesh_file}")

        inert = lk.find("inertial")
        if inert is None:
            # arm_base has no inertial in upstream URDF
            mass = ARM_BASE_MASS
            com = (0.0, 0.0, 0.045)
            ixx, iyy, izz, ixy, ixz, iyz = ARM_BASE_INERTIA
            inertia_urdf = (ixx, ixy, ixz, iyy, iyz, izz)
        else:
            mass = float(inert.find("mass").attrib["value"])
            origin = inert.find("origin")
            com = _parse_vec3(origin.attrib.get("xyz") if origin is not None else None)
            ia = inert.find("inertia").attrib
            inertia_urdf = (
                float(ia["ixx"]),
                float(ia["ixy"]),
                float(ia["ixz"]),
                float(ia["iyy"]),
                float(ia["iyz"]),
                float(ia["izz"]),
            )
        _validate_inertia(f"{side}_{clean}", mass, inertia_urdf)
        links[clean] = LinkSpec(
            suffix=suffix,
            clean_suffix=clean,
            mesh_file=mesh_file,
            mass=mass,
            com=com,
            inertia_urdf=inertia_urdf,
        )

    joints: list[JointSpec] = []
    for j in root.findall("joint"):
        if j.attrib["type"] != "revolute":
            continue
        jname = j.attrib["name"]
        idx = int(jname.replace("joint", ""))
        parent_clean = _clean_link_name(upstream_model, j.find("parent").attrib["link"])
        child_clean = _clean_link_name(upstream_model, j.find("child").attrib["link"])
        origin = j.find("origin")
        xyz = _parse_vec3(origin.attrib.get("xyz") if origin is not None else None)
        rpy = _parse_vec3(origin.attrib.get("rpy") if origin is not None else None)
        axis = _parse_vec3(j.find("axis").attrib["xyz"])
        lim = j.find("limit").attrib
        joints.append(
            JointSpec(
                index=idx,
                parent_clean=parent_clean,
                child_clean=child_clean,
                xyz=xyz,
                rpy=rpy,
                axis=axis,
                lower=float(lim["lower"]),
                upper=float(lim["upper"]),
                effort=float(lim["effort"]),
                velocity=float(lim["velocity"]),
            )
        )
    joints.sort(key=lambda s: s.index)
    if len(joints) != 7:
        raise ValueError(f"Expected 7 revolute joints for {side}, got {len(joints)}")

    srdf_root = ET.fromstring(srdf_path.read_text(encoding="utf-8"))
    disabled: list[tuple[str, str, str]] = []
    for dc in srdf_root.findall("disable_collisions"):
        l1 = _clean_link_name(upstream_model, dc.attrib["link1"])
        l2 = _clean_link_name(upstream_model, dc.attrib["link2"])
        reason = dc.attrib.get("reason", "Never")
        disabled.append((l1, l2, reason))

    return ArmSpec(
        side=side,
        upstream_model=upstream_model,
        links=links,
        joints=joints,
        srdf_disabled_pairs=disabled,
    )


def _link_collision_primitives(clean_link: str) -> list[dict[str, Any]]:
    """Tightly fitted collision primitives in link-local frame (from measured STL bounds)."""
    # Measured bounds (both L/R share symmetric envelopes within +-0.004 m Y offset):
    #   arm_base: z=[0, 0.104], r~0.056
    #   link_1:   z=[0.093, 0.232], r~0.056
    #   link_2:   z=[-0.057, 0.189], y=[-0.070, 0.070]
    #   link_3:   z=[-0.135, 0.048], r~0.050
    #   link_4:   z=[-0.047, 0.137], y=[-0.065, 0.065]
    #   link_5:   z=[-0.137, 0.019], r~0.046
    #   link_6:   r~0.044 sphere
    #   link_7:   z=[-0.029, 0.097], x=[-0.058, 0.058], y=[-0.035, 0.035]
    if clean_link == "arm_base":
        return [{"type": "cylinder", "fromto": (0.0, 0.0, 0.0, 0.0, 0.0, 0.104), "radius": 0.056}]
    if clean_link == "link_1":
        return [{"type": "capsule", "fromto": (0.0, 0.0, 0.115, 0.0, 0.0, 0.195), "radius": 0.055}]
    if clean_link == "link_2":
        return [
            {"type": "cylinder", "fromto": (0.0, -0.064, 0.0, 0.0, 0.064, 0.0), "radius": 0.054},
            {"type": "capsule", "fromto": (0.0, 0.0, 0.02, 0.0, 0.0, 0.185), "radius": 0.050},
        ]
    if clean_link == "link_3":
        return [{"type": "capsule", "fromto": (0.0, 0.0, -0.130, 0.0, 0.0, 0.020), "radius": 0.048}]
    if clean_link == "link_4":
        return [
            {"type": "cylinder", "fromto": (0.0, -0.058, 0.0, 0.0, 0.058, 0.0), "radius": 0.045},
            {"type": "capsule", "fromto": (0.0, 0.0, 0.015, 0.0, 0.0, 0.135), "radius": 0.043},
        ]
    if clean_link == "link_5":
        return [{"type": "capsule", "fromto": (0.0, 0.0, -0.130, 0.0, 0.0, -0.010), "radius": 0.044}]
    if clean_link == "link_6":
        return [{"type": "sphere", "pos": (0.0, 0.0, 0.0), "radius": 0.042}]
    if clean_link == "link_7":
        return [
            {"type": "cylinder", "fromto": (0.0, 0.0, 0.0, 0.0, 0.0, 0.097), "radius": 0.036},
            {"type": "cylinder", "fromto": (-0.050, 0.0, 0.0, 0.050, 0.0, 0.0), "radius": 0.032},
        ]
    raise ValueError(f"No collision primitive defined for {clean_link}")


def _stand_collision_primitives(stand_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    span = float(stand_cfg["shoulder_span"])
    c_off = float(stand_cfg["caster_xy_offset"])
    plate_z = 0.5 * (float(stand_cfg["xbase_plate_z_min"]) + float(stand_cfg["xbase_plate_z_max"]))
    plate_h = float(stand_cfg["xbase_plate_z_max"]) - float(stand_cfg["xbase_plate_z_min"])
    bell_z_min = float(stand_cfg["bell_z_min"])
    bell_z_max = float(stand_cfg["bell_z_max"])
    col_z_max = float(stand_cfg["column_z_max"])
    sh = float(stand_cfg["shoulder_height"])
    half_leg_diag = math.hypot(c_off, c_off)

    prims: list[dict[str, Any]] = [
        {
            "name": "stand_base_disk_col",
            "type": "cylinder",
            "pos": (0.0, 0.0, 0.5 * float(stand_cfg["xbase_plate_z_max"])),
            "size": (float(stand_cfg["xbase_disk_radius"]), 0.5 * float(stand_cfg["xbase_plate_z_max"])),
            "euler": (0.0, 0.0, 0.0),
        },
        {
            "name": "stand_bell_lower_col",
            "type": "cylinder",
            "fromto": (0.0, 0.0, bell_z_min, 0.0, 0.0, bell_z_min + 0.55 * (bell_z_max - bell_z_min)),
            "radius": float(stand_cfg["bell_bottom_radius"]) * 0.96,
        },
        {
            "name": "stand_bell_upper_col",
            "type": "cylinder",
            "fromto": (0.0, 0.0, bell_z_min + 0.55 * (bell_z_max - bell_z_min), 0.0, 0.0, bell_z_max),
            "radius": float(stand_cfg["bell_bottom_radius"]) * 0.72,
        },
        {
            "name": "stand_column_col",
            "type": "cylinder",
            "fromto": (0.0, 0.0, bell_z_max, 0.0, 0.0, col_z_max),
            "radius": float(stand_cfg["column_radius"]),
        },
        {
            "name": "stand_neck_col",
            "type": "cylinder",
            "fromto": (0.0, 0.0, col_z_max, 0.0, 0.0, sh),
            "radius": float(stand_cfg["neck_radius"]),
        },
        {
            "name": "stand_t_hub_col",
            "type": "cylinder",
            "fromto": (0.0, -0.5 * span, sh, 0.0, 0.5 * span, sh),
            "radius": float(stand_cfg["t_hub_radius"]),
        },
    ]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            tag = f"{'p' if sx > 0 else 'n'}x{'p' if sy > 0 else 'n'}y"
            yaw = math.atan2(sy, sx)
            prims.append(
                {
                    "name": f"stand_leg_{tag}_col",
                    "type": "box",
                    "pos": (0.5 * sx * c_off, 0.5 * sy * c_off, plate_z),
                    "size": (0.5 * half_leg_diag, 0.5 * float(stand_cfg["xbase_leg_width"]), 0.5 * plate_h),
                    "euler": (0.0, 0.0, yaw),
                }
            )
            prims.append(
                {
                    "name": f"stand_caster_{tag}_col",
                    "type": "cylinder",
                    "pos": (sx * c_off, sy * c_off, float(stand_cfg["caster_wheel_radius"])),
                    "size": (float(stand_cfg["caster_wheel_radius"]), 0.5 * float(stand_cfg["caster_wheel_width"])),
                    "euler": (math.pi / 2.0, 0.0, 0.0),
                }
            )
    return prims


def generate_stand_meshes(stand_cfg: dict[str, Any]) -> None:
    """Create watertight procedural stand STLs in meters matching the physical photo."""
    STAND_MESH_DIR.mkdir(parents=True, exist_ok=True)
    c_off = float(stand_cfg["caster_xy_offset"])
    w_r = float(stand_cfg["caster_wheel_radius"])
    w_w = float(stand_cfg["caster_wheel_width"])
    z0 = float(stand_cfg["xbase_plate_z_min"])
    z1 = float(stand_cfg["xbase_plate_z_max"])
    plate_h = z1 - z0
    plate_zc = 0.5 * (z0 + z1)
    disk_r = float(stand_cfg["xbase_disk_radius"])
    leg_w = float(stand_cfg["xbase_leg_width"])
    bell_z0 = float(stand_cfg["bell_z_min"])
    bell_z1 = float(stand_cfg["bell_z_max"])
    bell_r0 = float(stand_cfg["bell_bottom_radius"])
    col_r = float(stand_cfg["column_radius"])
    col_z0 = float(stand_cfg["column_z_min"])
    col_z1 = float(stand_cfg["column_z_max"])
    neck_z0 = float(stand_cfg["neck_z_min"])
    neck_z1 = float(stand_cfg["neck_z_max"])
    neck_r = float(stand_cfg["neck_radius"])
    hub_r = float(stand_cfg["t_hub_radius"])
    span = float(stand_cfg["shoulder_span"])

    # 1. stand_xbase.stl: central circular flange disk + 4 tapered X-legs + caster housings + wheels
    xbase_parts: list[trimesh.Trimesh] = []
    center_disk = trimesh.creation.cylinder(radius=disk_r, height=plate_h, sections=64)
    center_disk.apply_translation([0.0, 0.0, plate_zc])
    xbase_parts.append(center_disk)

    # Raised bolt ring matching photo flange
    bolt_ring = trimesh.creation.cylinder(radius=disk_r * 0.78, height=0.008, sections=64)
    bolt_ring.apply_translation([0.0, 0.0, z1 + 0.004])
    xbase_parts.append(bolt_ring)

    leg_len = math.hypot(c_off, c_off) + 0.02
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            yaw = math.atan2(sy, sx)
            # Swept trapezoidal leg extruded along Z
            leg_poly = trimesh.creation.box(extents=[leg_len, leg_w, plate_h])
            leg_poly.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
            leg_poly.apply_translation([0.5 * sx * c_off, 0.5 * sy * c_off, plate_zc])
            xbase_parts.append(leg_poly)

            # Rounded foot tip cap
            tip = trimesh.creation.cylinder(radius=0.5 * leg_w, height=plate_h, sections=32)
            tip.apply_translation([sx * c_off, sy * c_off, plate_zc])
            xbase_parts.append(tip)

            # Caster mounting fork housing
            fork = trimesh.creation.cylinder(radius=0.024, height=z0 - w_r * 0.85, sections=24)
            fork.apply_translation([sx * c_off, sy * c_off, 0.5 * (z0 + w_r * 0.85)])
            xbase_parts.append(fork)

            # Caster wheel touching z = 0
            wheel = trimesh.creation.cylinder(radius=w_r, height=w_w, sections=32)
            wheel.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
            wheel.apply_translation([sx * c_off, sy * c_off, w_r])
            xbase_parts.append(wheel)

    xbase_mesh = trimesh.util.concatenate(xbase_parts)
    xbase_mesh.process(validate=True)
    xbase_mesh.export(STAND_MESH_DIR / "stand_xbase.stl")

    # 2. stand_column.stl: lower conical bell housing + flange collar + vertical cylindrical column
    col_parts: list[trimesh.Trimesh] = []
    # Smooth revolved bell + column profile matching photo
    profile = np.array(
        [
            [0.0, bell_z0],
            [bell_r0, bell_z0],
            [bell_r0, bell_z0 + 0.045],
            [bell_r0 * 0.90, bell_z0 + 0.115],
            [col_r * 1.15, bell_z1 - 0.025],
            [col_r * 1.04, bell_z1],
            [col_r, bell_z1 + 0.005],
            [col_r, col_z1 - 0.015],
            [col_r * 1.06, col_z1 - 0.015],
            [col_r * 1.06, col_z1],
            [0.0, col_z1],
        ],
        dtype=np.float64,
    )
    bell_col = trimesh.creation.revolve(profile, sections=64)
    col_parts.append(bell_col)

    column_mesh = trimesh.util.concatenate(col_parts)
    column_mesh.process(validate=True)
    column_mesh.export(STAND_MESH_DIR / "stand_column.stl")

    # 3. stand_t_mount.stl: upper tapered neck + horizontal coaxial T-hub flush at y=+-span/2
    t_parts: list[trimesh.Trimesh] = []
    neck_profile = np.array(
        [
            [0.0, neck_z0],
            [col_r * 0.96, neck_z0],
            [col_r * 0.92, neck_z0 + 0.04],
            [neck_r, neck_z0 + 0.08],
            [neck_r, neck_z1],
            [0.0, neck_z1],
        ],
        dtype=np.float64,
    )
    neck = trimesh.creation.revolve(neck_profile, sections=48)
    t_parts.append(neck)

    # Rounded top cap over coaxial hub intersection
    top_cap = trimesh.creation.icosphere(subdivisions=3, radius=neck_r)
    top_cap.apply_translation([0.0, 0.0, neck_z1])
    t_parts.append(top_cap)

    # Horizontal coaxial cylinder ending flush at y = +-span/2
    hub = trimesh.creation.cylinder(radius=hub_r, height=span, sections=64)
    hub.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    hub.apply_translation([0.0, 0.0, neck_z1])
    t_parts.append(hub)

    # Subtle side mounting collars inside y = +-span/2
    for sy in (-1.0, 1.0):
        collar = trimesh.creation.cylinder(radius=hub_r * 1.05, height=0.012, sections=64)
        collar.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
        collar.apply_translation([0.0, sy * (0.5 * span - 0.006), neck_z1])
        t_parts.append(collar)

    t_mesh = trimesh.util.concatenate(t_parts)
    t_mesh.process(validate=True)
    t_mesh.export(STAND_MESH_DIR / "stand_t_mount.stl")


def _prim_to_urdf_geom(prim: dict[str, Any]) -> str:
    ptype = prim["type"]
    if "fromto" in prim:
        p1 = np.array(prim["fromto"][:3], dtype=np.float64)
        p2 = np.array(prim["fromto"][3:], dtype=np.float64)
        mid = 0.5 * (p1 + p2)
        vec = p2 - p1
        length = float(np.linalg.norm(vec))
        if length < 1e-9:
            rpy = (0.0, 0.0, 0.0)
        else:
            z_axis = np.array([0.0, 0.0, 1.0])
            d = vec / length
            rot, _ = Rotation.align_vectors([d], [z_axis])
            rpy = tuple(float(v) for v in rot.as_euler("xyz"))
        r = float(prim["radius"])
        tag = "cylinder" if ptype == "cylinder" else "cylinder"
        return (
            f'      <origin xyz="{_fmt(mid, 6)}" rpy="{_fmt(rpy, 6)}"/>\n'
            f'      <geometry><{tag} radius="{r:.6g}" length="{length:.6g}"/></geometry>'
        )
    if ptype == "sphere":
        return (
            f'      <origin xyz="{_fmt(prim["pos"], 6)}" rpy="0 0 0"/>\n'
            f'      <geometry><sphere radius="{float(prim["radius"]):.6g}"/></geometry>'
        )
    if ptype == "cylinder":
        r, half_len = prim["size"]
        return (
            f'      <origin xyz="{_fmt(prim["pos"], 6)}" rpy="{_fmt(prim["euler"], 6)}"/>\n'
            f'      <geometry><cylinder radius="{float(r):.6g}" length="{float(2.0 * half_len):.6g}"/></geometry>'
        )
    if ptype == "box":
        sx, sy, sz = prim["size"]
        return (
            f'      <origin xyz="{_fmt(prim["pos"], 6)}" rpy="{_fmt(prim["euler"], 6)}"/>\n'
            f'      <geometry><box size="{_fmt((2*sx, 2*sy, 2*sz), 6)}"/></geometry>'
        )
    raise ValueError(f"Unsupported primitive: {prim}")


def _urdf_arm_xml(
    arm: ArmSpec,
    mounts: dict[str, Any],
    mesh_prefix: str = "../meshes/",
) -> str:
    s = arm.side
    out: list[str] = []

    for clean in ["arm_base"] + [f"link_{i}" for i in range(1, 8)]:
        lk = arm.links[clean]
        lname = f"{s}_{clean}"
        mat = "rokae_dark" if clean == "arm_base" else "rokae_shell"
        ixx, ixy, ixz, iyy, iyz, izz = lk.inertia_urdf
        out.append(f'  <link name="{lname}">')
        out.append("    <visual>")
        out.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
        out.append(f'      <geometry><mesh filename="{mesh_prefix}{lk.mesh_file}" scale="0.001 0.001 0.001"/></geometry>')
        out.append(f'      <material name="{mat}"/>')
        out.append("    </visual>")
        out.append("    <inertial>")
        out.append(f'      <origin xyz="{_fmt(lk.com, 8)}" rpy="0 0 0"/>')
        out.append(f'      <mass value="{lk.mass:.6g}"/>')
        out.append(
            f'      <inertia ixx="{ixx:.8g}" ixy="{ixy:.8g}" ixz="{ixz:.8g}" '
            f'iyy="{iyy:.8g}" iyz="{iyz:.8g}" izz="{izz:.8g}"/>'
        )
        out.append("    </inertial>")
        for prim in _link_collision_primitives(clean):
            out.append("    <collision>")
            out.append(_prim_to_urdf_geom(prim))
            out.append("    </collision>")
        out.append("  </link>")

    for j in arm.joints:
        out.append(f'  <joint name="{s}_joint_{j.index}" type="revolute">')
        out.append(f'    <parent link="{s}_{j.parent_clean}"/>')
        out.append(f'    <child link="{s}_{j.child_clean}"/>')
        out.append(f'    <origin xyz="{_fmt(j.xyz, 8)}" rpy="{_fmt(j.rpy, 8)}"/>')
        out.append(f'    <axis xyz="{_fmt(j.axis, 8)}"/>')
        out.append(
            f'    <limit lower="{j.lower:.8g}" upper="{j.upper:.8g}" '
            f'effort="{j.effort:.8g}" velocity="{j.velocity:.8g}"/>'
        )
        out.append("  </joint>")

    # Reserved frames on link_7
    for frame_key, link_suffix in [
        ("tcp_offset", "tcp"),
        ("eef_mount", "eef_mount"),
        ("wrist_cam_mount", "wrist_cam_mount"),
    ]:
        out.append(f'  <link name="{s}_{link_suffix}"/>')
        out.append(f'  <joint name="{s}_{link_suffix}_joint" type="fixed">')
        out.append(f'    <parent link="{s}_link_7"/>')
        out.append(f'    <child link="{s}_{link_suffix}"/>')
        out.append(
            f'    <origin xyz="{_fmt(mounts[frame_key + "_xyz"], 8)}" '
            f'rpy="{_fmt(mounts[frame_key + "_rpy"], 8)}"/>'
        )
        out.append("  </joint>")

    return "\n".join(out)


def _urdf_materials() -> str:
    return """  <material name="rokae_shell"><color rgba="0.84 0.85 0.87 1.0"/></material>
  <material name="rokae_dark"><color rgba="0.22 0.23 0.25 1.0"/></material>
  <material name="stand_metal"><color rgba="0.64 0.66 0.68 1.0"/></material>"""


def write_urdfs(cfg: dict[str, Any], arms: dict[str, ArmSpec]) -> None:
    mounts = cfg["mounts"]
    stand = cfg["stand"]
    stand_total_mass = float(stand["xbase_mass"]) + float(stand["column_mass"])
    sh = float(stand["shoulder_height"])
    col_ix, col_iy, col_iz = _cyl_inertia(stand_total_mass, float(stand["column_radius"]), sh)

    # Single-arm standalone URDFs
    for side in ("left", "right"):
        arm = arms[side]
        content = f"""<?xml version="1.0" encoding="UTF-8"?>
<robot name="rokae_ar5_{side}">
{_urdf_materials()}
  <link name="base_link"/>
  <joint name="{side}_base_fixed" type="fixed">
    <parent link="base_link"/>
    <child link="{side}_arm_base"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
{_urdf_arm_xml(arm, mounts, mesh_prefix="../meshes/")}
</robot>
"""
        (URDF_DIR / f"rokae_ar5_{side}.urdf").write_text(content, encoding="utf-8")

    # Full bimanual URDF with parametric stand
    stand_cols = "\n".join(
        f"    <collision>\n{_prim_to_urdf_geom(p)}\n    </collision>"
        for p in _stand_collision_primitives(stand)
    )
    bimanual_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<robot name="{cfg['robot_name']}">
{_urdf_materials()}
  <link name="base_link"/>
  <joint name="stand_fixed" type="fixed">
    <parent link="base_link"/>
    <child link="stand_pedestal"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
  <link name="stand_pedestal">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/stand/stand_xbase.stl" scale="1 1 1"/></geometry>
      <material name="stand_metal"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/stand/stand_column.stl" scale="1 1 1"/></geometry>
      <material name="stand_metal"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/stand/stand_t_mount.stl" scale="1 1 1"/></geometry>
      <material name="stand_metal"/>
    </visual>
    <inertial>
      <origin xyz="0 0 {0.42 * sh:.6g}" rpy="0 0 0"/>
      <mass value="{stand_total_mass:.6g}"/>
      <inertia ixx="{col_ix:.6g}" ixy="0" ixz="0" iyy="{col_iy:.6g}" iyz="0" izz="{col_iz:.6g}"/>
    </inertial>
{stand_cols}
  </link>
  <link name="head_cam_mount"/>
  <joint name="head_cam_mount_joint" type="fixed">
    <parent link="stand_pedestal"/>
    <child link="head_cam_mount"/>
    <origin xyz="{_fmt(mounts['head_cam_mount_xyz'], 8)}" rpy="{_fmt(mounts['head_cam_mount_rpy'], 8)}"/>
  </joint>
  <joint name="left_arm_mount" type="fixed">
    <parent link="stand_pedestal"/>
    <child link="left_arm_base"/>
    <origin xyz="{_fmt(cfg['arms']['left']['mount_xyz'], 8)}" rpy="{_fmt(cfg['arms']['left']['mount_rpy'], 8)}"/>
  </joint>
{_urdf_arm_xml(arms['left'], mounts, mesh_prefix="../meshes/")}
  <joint name="right_arm_mount" type="fixed">
    <parent link="stand_pedestal"/>
    <child link="right_arm_base"/>
    <origin xyz="{_fmt(cfg['arms']['right']['mount_xyz'], 8)}" rpy="{_fmt(cfg['arms']['right']['mount_rpy'], 8)}"/>
  </joint>
{_urdf_arm_xml(arms['right'], mounts, mesh_prefix="../meshes/")}
</robot>
"""
    (URDF_DIR / "rokae_ar5_bimanual.urdf").write_text(bimanual_content, encoding="utf-8")


def _mj_prim_geom(prim: dict[str, Any], name: str) -> str:
    ptype = prim["type"]
    if "fromto" in prim:
        return (
            f'<geom name="{name}" class="collision" type="{ptype}" '
            f'fromto="{_fmt(prim["fromto"], 6)}" size="{float(prim["radius"]):.6g}"/>'
        )
    if ptype == "sphere":
        return (
            f'<geom name="{name}" class="collision" type="sphere" '
            f'pos="{_fmt(prim["pos"], 6)}" size="{float(prim["radius"]):.6g}"/>'
        )
    if ptype == "cylinder":
        return (
            f'<geom name="{name}" class="collision" type="cylinder" '
            f'pos="{_fmt(prim["pos"], 6)}" euler="{_fmt(prim["euler"], 6)}" '
            f'size="{_fmt(prim["size"], 6)}"/>'
        )
    if ptype == "box":
        return (
            f'<geom name="{name}" class="collision" type="box" '
            f'pos="{_fmt(prim["pos"], 6)}" euler="{_fmt(prim["euler"], 6)}" '
            f'size="{_fmt(prim["size"], 6)}"/>'
        )
    raise ValueError(f"Unsupported MJCF primitive: {prim}")


def _mj_arm_body_xml(
    arm: ArmSpec,
    mounts: dict[str, Any],
    mount_xyz: tuple[float, float, float],
    mount_rpy: tuple[float, float, float],
    indent: str = "    ",
) -> str:
    s = arm.side
    lines: list[str] = []
    q_mount = _rpy_to_mj_quat(mount_rpy)
    base_lk = arm.links["arm_base"]
    lines.append(
        f'{indent}<body name="{s}_arm_base" pos="{_fmt(mount_xyz, 8)}" quat="{_fmt(q_mount, 10)}">'
    )
    lines.append(
        f'{indent}  <inertial pos="{_fmt(base_lk.com, 8)}" mass="{base_lk.mass:.6g}" '
        f'fullinertia="{_fmt(_urdf_to_mj_fullinertia(base_lk.inertia_urdf), 8)}"/>'
    )
    lines.append(
        f'{indent}  <geom name="{s}_arm_base_vis" class="visual" material="rokae_dark" '
        f'mesh="{s}_arm_base_mesh"/>'
    )
    for k, prim in enumerate(_link_collision_primitives("arm_base")):
        lines.append(f'{indent}  {_mj_prim_geom(prim, f"{s}_arm_base_col_{k}")}')

    cur_indent = indent + "  "
    for j in arm.joints:
        lk = arm.links[j.child_clean]
        jclass = (
            "arm_large" if j.index <= 2 else ("arm_medium" if j.index <= 4 else "arm_wrist")
        )
        q_j = _rpy_to_mj_quat(j.rpy)
        quat_attr = f' quat="{_fmt(q_j, 10)}"' if any(abs(v) > 1e-12 for v in j.rpy) else ""
        lines.append(
            f'{cur_indent}<body name="{s}_{j.child_clean}" pos="{_fmt(j.xyz, 8)}"{quat_attr}>'
        )
        lines.append(
            f'{cur_indent}  <inertial pos="{_fmt(lk.com, 8)}" mass="{lk.mass:.6g}" '
            f'fullinertia="{_fmt(_urdf_to_mj_fullinertia(lk.inertia_urdf), 8)}"/>'
        )
        lines.append(
            f'{cur_indent}  <joint name="{s}_joint_{j.index}" class="{jclass}" '
            f'axis="{_fmt(j.axis, 8)}" range="{j.lower:.8g} {j.upper:.8g}"/>'
        )
        lines.append(
            f'{cur_indent}  <geom name="{s}_{j.child_clean}_vis" class="visual" '
            f'material="rokae_shell" mesh="{s}_{j.child_clean}_mesh"/>'
        )
        for k, prim in enumerate(_link_collision_primitives(j.child_clean)):
            lines.append(f'{cur_indent}  {_mj_prim_geom(prim, f"{s}_{j.child_clean}_col_{k}")}')
        if j.index == 7:
            lines.append(
                f'{cur_indent}  <site name="{s}_tcp" pos="{_fmt(mounts["tcp_offset_xyz"], 8)}" '
                f'quat="{_fmt(_rpy_to_mj_quat(tuple(mounts["tcp_offset_rpy"])), 10)}" '
                'size="0.008" rgba="0.1 0.9 0.2 0.9" group="4"/>'
            )
            lines.append(
                f'{cur_indent}  <site name="{s}_eef_mount" pos="{_fmt(mounts["eef_mount_xyz"], 8)}" '
                f'quat="{_fmt(_rpy_to_mj_quat(tuple(mounts["eef_mount_rpy"])), 10)}" '
                'size="0.006" rgba="0.2 0.6 1.0 0.7" group="4"/>'
            )
            lines.append(
                f'{cur_indent}  <site name="{s}_wrist_cam_site" pos="{_fmt(mounts["wrist_cam_mount_xyz"], 8)}" '
                f'quat="{_fmt(_rpy_to_mj_quat(tuple(mounts["wrist_cam_mount_rpy"])), 10)}" '
                'size="0.005" rgba="1.0 0.5 0.0 0.8" group="4"/>'
            )
            # MuJoCo camera looks along local -Z with +Y up; align viewing axis to +Z_link7 (outward flange)
            lines.append(
                f'{cur_indent}  <camera name="{s}_wrist_cam" pos="{_fmt(mounts["wrist_cam_mount_xyz"], 8)}" '
                'xyaxes="0 -1 0 -1 0 0" fovy="58"/>'
            )
        cur_indent += "  "

    for depth in range(7, -1, -1):
        lines.append(f"{indent + '  ' * depth}</body>")
    return "\n".join(lines)


def _mj_actuators_xml(arms_list: list[ArmSpec]) -> str:
    kp_map = {1: 450.0, 2: 450.0, 3: 300.0, 4: 300.0, 5: 120.0, 6: 120.0, 7: 120.0}
    kv_map = {1: 45.0, 2: 45.0, 3: 30.0, 4: 30.0, 5: 12.0, 6: 12.0, 7: 12.0}
    lines = ["  <actuator>"]
    for arm in arms_list:
        s = arm.side
        for j in arm.joints:
            lines.append(
                f'    <position name="{s}_joint_{j.index}_ctrl" joint="{s}_joint_{j.index}" '
                f'kp="{kp_map[j.index]:.1f}" kv="{kv_map[j.index]:.1f}" '
                f'ctrllimited="true" ctrlrange="{j.lower:.8g} {j.upper:.8g}" '
                f'forcelimited="true" forcerange="{-j.effort:.8g} {j.effort:.8g}"/>'
            )
    lines.append("  </actuator>")
    return "\n".join(lines)


def _mj_sensors_xml(arms_list: list[ArmSpec]) -> str:
    lines = ["  <sensor>"]
    for arm in arms_list:
        s = arm.side
        for j in arm.joints:
            lines.append(f'    <jointpos name="{s}_jpos_{j.index}" joint="{s}_joint_{j.index}"/>')
        for j in arm.joints:
            lines.append(f'    <jointvel name="{s}_jvel_{j.index}" joint="{s}_joint_{j.index}"/>')
        for j in arm.joints:
            lines.append(f'    <actuatorfrc name="{s}_jtrq_{j.index}" actuator="{s}_joint_{j.index}_ctrl"/>')
        lines.append(f'    <force name="{s}_tcp_force" site="{s}_tcp"/>')
        lines.append(f'    <torque name="{s}_tcp_torque" site="{s}_tcp"/>')
        lines.append(f'    <framepos name="{s}_tcp_pos" objtype="site" objname="{s}_tcp"/>')
        lines.append(f'    <framequat name="{s}_tcp_quat" objtype="site" objname="{s}_tcp"/>')
    lines.append("  </sensor>")
    return "\n".join(lines)


def _mj_contacts_xml(arms_list: list[ArmSpec], include_stand: bool) -> str:
    lines = ["  <contact>"]
    for arm in arms_list:
        s = arm.side
        for l1, l2, _reason in arm.srdf_disabled_pairs:
            lines.append(f'    <exclude body1="{s}_{l1}" body2="{s}_{l2}"/>')
        # Upstream SRDF omits link_5 <-> link_7 despite sharing cross-wrist center (0, 0, 0) via link_6.
        if ("link_5", "link_7") not in {(a, b) for a, b, _ in arm.srdf_disabled_pairs} | {(b, a) for a, b, _ in arm.srdf_disabled_pairs}:
            lines.append(f'    <exclude body1="{s}_link_5" body2="{s}_link_7"/>')
        if include_stand:
            lines.append(f'    <exclude body1="stand_pedestal" body2="{s}_arm_base"/>')
            lines.append(f'    <exclude body1="stand_pedestal" body2="{s}_link_1"/>')
    lines.append("  </contact>")
    return "\n".join(lines)


def _write_mj_assets_xml(arms: dict[str, ArmSpec]) -> None:
    mesh_lines = [
        '    <mesh name="stand_xbase_mesh" file="stand/stand_xbase.stl" scale="1 1 1"/>',
        '    <mesh name="stand_column_mesh" file="stand/stand_column.stl" scale="1 1 1"/>',
        '    <mesh name="stand_t_mount_mesh" file="stand/stand_t_mount.stl" scale="1 1 1"/>',
    ]
    for side in ("left", "right"):
        arm = arms[side]
        for clean in ["arm_base"] + [f"link_{i}" for i in range(1, 8)]:
            lk = arm.links[clean]
            mesh_lines.append(
                f'    <mesh name="{side}_{clean}_mesh" file="{lk.mesh_file}" scale="0.001 0.001 0.001"/>'
            )
    content = f"""<mujocoinclude>
  <default>
    <default class="rokae_ar5">
      <geom solref="0.01 1" solimp="0.9 0.95 0.001"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="collision">
        <geom contype="1" conaffinity="1" group="3" rgba="0.2 0.7 0.9 0.35"/>
      </default>
      <default class="arm_large">
        <joint type="hinge" limited="true" armature="0.08" damping="4.0" frictionloss="0.2"/>
      </default>
      <default class="arm_medium">
        <joint type="hinge" limited="true" armature="0.04" damping="2.0" frictionloss="0.1"/>
      </default>
      <default class="arm_wrist">
        <joint type="hinge" limited="true" armature="0.02" damping="1.0" frictionloss="0.05"/>
      </default>
    </default>
  </default>
  <asset>
    <material name="rokae_shell" rgba="0.84 0.85 0.87 1.0" specular="0.35" shininess="0.3"/>
    <material name="rokae_dark" rgba="0.20 0.21 0.23 1.0" specular="0.3" shininess="0.25"/>
    <material name="rokae_orange" rgba="0.90 0.34 0.16 1.0" specular="0.25" shininess="0.2"/>
    <material name="stand_metal" rgba="0.64 0.66 0.68 1.0" specular="0.45" shininess="0.35"/>
    <material name="caster_dark" rgba="0.18 0.19 0.20 1.0" specular="0.1" shininess="0.1"/>
{chr(10).join(mesh_lines)}
  </asset>
</mujocoinclude>
"""
    (MJCF_DIR / "assets.xml").write_text(content, encoding="utf-8")


def _write_bimanual_mjcf_raw(
    cfg: dict[str, Any],
    arms: dict[str, ArmSpec],
    keyframes: dict[str, list[float]] | None = None,
) -> Path:
    stand = cfg["stand"]
    mounts = cfg["mounts"]
    sh = float(stand["shoulder_height"])
    stand_total_mass = float(stand["xbase_mass"]) + float(stand["column_mass"])
    col_ix, col_iy, col_iz = _cyl_inertia(stand_total_mass, float(stand["column_radius"]), sh)
    stand_cols = "\n".join(
        f'      {_mj_prim_geom(p, p["name"])}' for p in _stand_collision_primitives(stand)
    )
    kf_xml = ""
    if keyframes:
        kf_lines = ["  <keyframe>"]
        for name, q in keyframes.items():
            kf_lines.append(
                f'    <key name="{name}" qpos="{_fmt(q, 6)}" ctrl="{_fmt(q, 6)}"/>'
            )
        kf_lines.append("  </keyframe>")
        kf_xml = "\n" + "\n".join(kf_lines)

    # Head camera looks forward-down (+X, slightly -Z) from above T-hub
    head_pos = tuple(mounts["head_cam_mount_xyz"])
    head_rot = Rotation.from_euler("xyz", mounts["head_cam_mount_rpy"]).as_matrix()
    # Camera frame: +X_cam right (-Y_body), +Y_cam up (+Z_body), -Z_cam forward (+X_body)
    cam_x = -head_rot[:, 1]
    cam_y = head_rot[:, 2]
    head_xyaxes = (*cam_x, *cam_y)

    content = f"""<?xml version="1.0"?>
<mujoco model="{cfg['robot_name']}">
  <compiler angle="radian" meshdir="../meshes"/>
  <option timestep="0.002" integrator="implicitfast" impratio="10" gravity="0 0 -9.81"/>
  <include file="assets.xml"/>
  <worldbody>
    <body name="stand_pedestal" pos="0 0 0" childclass="rokae_ar5">
      <inertial pos="0 0 {0.42 * sh:.6g}" mass="{stand_total_mass:.6g}" diaginertia="{col_ix:.6g} {col_iy:.6g} {col_iz:.6g}"/>
      <geom name="stand_xbase_vis" class="visual" material="stand_metal" mesh="stand_xbase_mesh"/>
      <geom name="stand_column_vis" class="visual" material="stand_metal" mesh="stand_column_mesh"/>
      <geom name="stand_t_mount_vis" class="visual" material="stand_metal" mesh="stand_t_mount_mesh"/>
{stand_cols}
      <site name="head_cam_site" pos="{_fmt(head_pos, 6)}" size="0.01" rgba="1.0 0.5 0.0 0.8" group="4"/>
      <camera name="head_cam" pos="{_fmt(head_pos, 6)}" xyaxes="{_fmt(head_xyaxes, 6)}" fovy="60"/>
{_mj_arm_body_xml(arms['left'], mounts, tuple(cfg['arms']['left']['mount_xyz']), tuple(cfg['arms']['left']['mount_rpy']), indent="      ")}
{_mj_arm_body_xml(arms['right'], mounts, tuple(cfg['arms']['right']['mount_xyz']), tuple(cfg['arms']['right']['mount_rpy']), indent="      ")}
    </body>
  </worldbody>
{_mj_contacts_xml([arms['left'], arms['right']], include_stand=True)}
{_mj_actuators_xml([arms['left'], arms['right']])}
{_mj_sensors_xml([arms['left'], arms['right']])}{kf_xml}
</mujoco>
"""
    path = MJCF_DIR / "rokae_ar5_bimanual.xml"
    path.write_text(content, encoding="utf-8")
    return path


def _solve_home_pose(cfg: dict[str, Any], bimanual_xml_path: Path) -> list[float]:
    """Compute a natural, symmetric, collision-free front-table ready pose via Mink IK."""
    import mink

    model = mujoco.MjModel.from_xml_path(str(bimanual_xml_path))
    configuration = mink.Configuration(model)

    # Symmetric seed posture: elbows flexed forward & slightly downward over the front table
    # With Rx(-pi/2) left and Rx(+pi/2) right, sagittal mirror negates joints 1, 3, 5, 7 (and keeps 2, 4, 6? Check).
    seed = np.array(
        [
            0.35, 0.55, -0.35, 1.35, 0.25, 0.45, 0.0,
            -0.35, 0.55, 0.35, 1.35, -0.25, 0.45, 0.0,
        ],
        dtype=np.float64,
    )
    configuration.update(seed)

    left_target_pos = np.array(cfg["keyframes"]["home_target_left_xyz"], dtype=np.float64)
    right_target_pos = np.array(cfg["keyframes"]["home_target_right_xyz"], dtype=np.float64)
    # Tool +Z pointing forward-down (+X, -Z) toward tabletop center
    rot_left = Rotation.from_euler("xyz", [0.0, math.radians(115.0), math.radians(-10.0)]).as_matrix()
    rot_right = Rotation.from_euler("xyz", [0.0, math.radians(115.0), math.radians(10.0)]).as_matrix()

    t_left = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot_left), left_target_pos)
    t_right = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot_right), right_target_pos)

    tasks = [
        mink.FrameTask("left_tcp", "site", position_cost=10.0, orientation_cost=1.0, lm_damping=1.0),
        mink.FrameTask("right_tcp", "site", position_cost=10.0, orientation_cost=1.0, lm_damping=1.0),
        mink.PostureTask(model, cost=0.2),
    ]
    tasks[0].set_target(t_left)
    tasks[1].set_target(t_right)
    tasks[2].set_target(seed)

    limits = [mink.ConfigurationLimit(model, gain=0.85)]
    dt = 0.05
    for _ in range(200):
        vel = mink.solve_ik(configuration, tasks, dt, solver="daqp", damping=1e-2, limits=limits)
        configuration.integrate_inplace(vel, dt)
        err_l = np.linalg.norm(tasks[0].compute_error(configuration)[:3])
        err_r = np.linalg.norm(tasks[1].compute_error(configuration)[:3])
        if max(err_l, err_r) < 1e-4:
            break

    q_home = configuration.q.copy()
    data = mujoco.MjData(model)
    data.qpos[:] = q_home
    mujoco.mj_forward(model, data)
    if data.ncon != 0:
        raise RuntimeError(f"Solved home pose has {data.ncon} contacts!")
    err_l = np.linalg.norm(data.site("left_tcp").xpos - left_target_pos)
    err_r = np.linalg.norm(data.site("right_tcp").xpos - right_target_pos)
    if max(err_l, err_r) > 5e-3:
        raise RuntimeError(f"Home IK failed to converge: err_l={err_l:.4f}, err_r={err_r:.4f}")
    return [round(float(x), 5) for x in q_home]


def write_mjcf_files(cfg: dict[str, Any], arms: dict[str, ArmSpec]) -> dict[str, list[float]]:
    _write_mj_assets_xml(arms)
    mounts = cfg["mounts"]
    scene_cfg = cfg["scene"]

    # First pass to solve home keyframe cleanly via Mink IK
    raw_path = _write_bimanual_mjcf_raw(cfg, arms, keyframes=None)
    home_q = _solve_home_pose(cfg, raw_path)
    t_pose_q = [0.0] * 14
    photo_q = list(cfg["keyframes"]["photo_pose_left"]) + list(cfg["keyframes"]["photo_pose_right"])
    keyframes = {"home": home_q, "t_pose": t_pose_q, "photo_pose": photo_q}

    # Final bimanual MJCF with verified keyframes
    _write_bimanual_mjcf_raw(cfg, arms, keyframes=keyframes)

    # Single-arm standalone MJCFs
    for side in ("left", "right"):
        arm = arms[side]
        sl = slice(0, 7) if side == "left" else slice(7, 14)
        content = f"""<?xml version="1.0"?>
<mujoco model="rokae_ar5_{side}">
  <compiler angle="radian" meshdir="../meshes"/>
  <option timestep="0.002" integrator="implicitfast" impratio="10" gravity="0 0 -9.81"/>
  <include file="assets.xml"/>
  <worldbody>
    <body name="world_mount" pos="0 0 0" childclass="rokae_ar5">
{_mj_arm_body_xml(arm, mounts, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), indent="      ")}
    </body>
  </worldbody>
{_mj_contacts_xml([arm], include_stand=False)}
{_mj_actuators_xml([arm])}
{_mj_sensors_xml([arm])}
  <keyframe>
    <key name="home" qpos="{_fmt(home_q[sl], 6)}" ctrl="{_fmt(home_q[sl], 6)}"/>
    <key name="t_pose" qpos="{_fmt(t_pose_q[sl], 6)}" ctrl="{_fmt(t_pose_q[sl], 6)}"/>
    <key name="photo_pose" qpos="{_fmt(photo_q[sl], 6)}" ctrl="{_fmt(photo_q[sl], 6)}"/>
  </keyframe>
</mujoco>
"""
        (MJCF_DIR / f"rokae_ar5_{side}.xml").write_text(content, encoding="utf-8")

    # Tabletop scene MJCF (opens directly in mujoco.viewer)
    tx = float(scene_cfg["table_center_x"])
    ty = float(scene_cfg["table_center_y"])
    tz = float(scene_cfg["table_top_z"])
    sx = 0.5 * float(scene_cfg["table_size_x"])
    sy = 0.5 * float(scene_cfg["table_size_y"])
    th = 0.5 * float(scene_cfg["table_thickness"])
    leg_h = 0.5 * (tz - 2.0 * th)
    scene_xml = f"""<?xml version="1.0"?>
<mujoco model="rokae_ar5_bimanual_scene">
  <include file="rokae_ar5_bimanual.xml"/>
  <statistic center="0.25 0.0 1.05" extent="1.6"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.38" specular="0.15 0.15 0.15"/>
    <rgba haze="0.18 0.22 0.28 1"/>
    <global azimuth="135" elevation="-18" offwidth="1280" offheight="960"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.91 0.95" rgb2="0.48 0.56 0.66" width="512" height="512"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.82 0.83 0.85" rgb2="0.72 0.74 0.76" width="512" height="512" mark="edge" markrgb="0.58 0.60 0.63"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="6 6" texuniform="true" reflectance="0.08"/>
    <material name="table_top_mat" rgba="0.55 0.42 0.30 1.0" specular="0.2" shininess="0.15"/>
    <material name="table_leg_mat" rgba="0.25 0.26 0.28 1.0" specular="0.3" shininess="0.25"/>
  </asset>
  <worldbody>
    <light pos="2.0 -1.5 3.2" dir="-0.5 0.35 -0.8" diffuse="0.9 0.9 0.88" castshadow="true"/>
    <light pos="-2.0 1.5 2.6" dir="0.6 -0.4 -0.7" diffuse="0.45 0.48 0.52" castshadow="false"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="floor_mat" contype="1" conaffinity="1"/>
    <body name="front_table" pos="{tx:.4g} {ty:.4g} 0">
      <geom name="table_top" type="box" pos="0 0 {tz - th:.4g}" size="{sx:.4g} {sy:.4g} {th:.4g}" material="table_top_mat" contype="1" conaffinity="1"/>
      <geom name="table_leg_fl" type="box" pos="{sx - 0.04:.4g} {sy - 0.04:.4g} {leg_h:.4g}" size="0.025 0.025 {leg_h:.4g}" material="table_leg_mat"/>
      <geom name="table_leg_fr" type="box" pos="{sx - 0.04:.4g} {-(sy - 0.04):.4g} {leg_h:.4g}" size="0.025 0.025 {leg_h:.4g}" material="table_leg_mat"/>
      <geom name="table_leg_bl" type="box" pos="{-(sx - 0.04):.4g} {sy - 0.04:.4g} {leg_h:.4g}" size="0.025 0.025 {leg_h:.4g}" material="table_leg_mat"/>
      <geom name="table_leg_br" type="box" pos="{-(sx - 0.04):.4g} {-(sy - 0.04):.4g} {leg_h:.4g}" size="0.025 0.025 {leg_h:.4g}" material="table_leg_mat"/>
    </body>
  </worldbody>
</mujoco>
"""
    (MJCF_DIR / "scene_bimanual.xml").write_text(scene_xml, encoding="utf-8")
    return keyframes


def write_ros2_packages(
    cfg: dict[str, Any],
    arms: dict[str, ArmSpec],
    keyframes: dict[str, list[float]],
) -> None:
    stand = cfg["stand"]
    mounts = cfg["mounts"]
    sh = float(stand["shoulder_height"])
    stand_total_mass = float(stand["xbase_mass"]) + float(stand["column_mass"])
    col_ix, col_iy, col_iz = _cyl_inertia(stand_total_mass, float(stand["column_radius"]), sh)

    # --- rokae_ar5_bimanual_description ---
    (ROS2_DESC_DIR / "package.xml").write_text(
        """<?xml version="1.0"?>
<package format="3">
  <name>rokae_ar5_bimanual_description</name>
  <version>0.1.0</version>
  <description>URDF/Xacro description, meshes, and ros2_control config for ROKAE AR5 bimanual platform.</description>
  <maintainer email="dev@example.com">User</maintainer>
  <license>Apache-2.0</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
  <exec_depend>xacro</exec_depend>
  <exec_depend>robot_state_publisher</exec_depend>
  <exec_depend>joint_state_publisher_gui</exec_depend>
  <exec_depend>rviz2</exec_depend>
  <export><build_type>ament_cmake</build_type></export>
</package>
""",
        encoding="utf-8",
    )
    (ROS2_DESC_DIR / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.8)
project(rokae_ar5_bimanual_description)
find_package(ament_cmake REQUIRED)
install(DIRECTORY urdf launch rviz DESTINATION share/${PROJECT_NAME})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../assets/meshes/
        DESTINATION share/${PROJECT_NAME}/meshes)
ament_package()
""",
        encoding="utf-8",
    )

    # Build arm macro xacro (supports left/right with exact parsed parameters)
    def _arm_macro_body(arm: ArmSpec) -> str:
        body = _urdf_arm_xml(arm, mounts, mesh_prefix="package://rokae_ar5_bimanual_description/meshes/")
        return body

    (ROS2_DESC_DIR / "urdf" / "ar5_arm_macro.xacro").write_text(
        f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="rokae_ar5_left_arm" params="parent mount_xyz mount_rpy">
    <joint name="left_arm_mount" type="fixed">
      <parent link="${{parent}}"/>
      <child link="left_arm_base"/>
      <origin xyz="${{mount_xyz}}" rpy="${{mount_rpy}}"/>
    </joint>
{_arm_macro_body(arms['left'])}
  </xacro:macro>

  <xacro:macro name="rokae_ar5_right_arm" params="parent mount_xyz mount_rpy">
    <joint name="right_arm_mount" type="fixed">
      <parent link="${{parent}}"/>
      <child link="right_arm_base"/>
      <origin xyz="${{mount_xyz}}" rpy="${{mount_rpy}}"/>
    </joint>
{_arm_macro_body(arms['right'])}
  </xacro:macro>
</robot>
""",
        encoding="utf-8",
    )

    stand_cols = "\n".join(
        f"      <collision>\n{_prim_to_urdf_geom(p)}\n      </collision>"
        for p in _stand_collision_primitives(stand)
    )
    (ROS2_DESC_DIR / "urdf" / "stand_macro.xacro").write_text(
        f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="rokae_ar5_stand" params="parent">
    <joint name="stand_fixed" type="fixed">
      <parent link="${{parent}}"/>
      <child link="stand_pedestal"/>
      <origin xyz="0 0 0" rpy="0 0 0"/>
    </joint>
    <link name="stand_pedestal">
      <visual>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <geometry><mesh filename="package://rokae_ar5_bimanual_description/meshes/stand/stand_xbase.stl" scale="1 1 1"/></geometry>
        <material name="stand_metal"/>
      </visual>
      <visual>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <geometry><mesh filename="package://rokae_ar5_bimanual_description/meshes/stand/stand_column.stl" scale="1 1 1"/></geometry>
        <material name="stand_metal"/>
      </visual>
      <visual>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <geometry><mesh filename="package://rokae_ar5_bimanual_description/meshes/stand/stand_t_mount.stl" scale="1 1 1"/></geometry>
        <material name="stand_metal"/>
      </visual>
      <inertial>
        <origin xyz="0 0 {0.42 * sh:.6g}" rpy="0 0 0"/>
        <mass value="{stand_total_mass:.6g}"/>
        <inertia ixx="{col_ix:.6g}" ixy="0" ixz="0" iyy="{col_iy:.6g}" iyz="0" izz="{col_iz:.6g}"/>
      </inertial>
{stand_cols}
    </link>
    <link name="head_cam_mount"/>
    <joint name="head_cam_mount_joint" type="fixed">
      <parent link="stand_pedestal"/>
      <child link="head_cam_mount"/>
      <origin xyz="{_fmt(mounts['head_cam_mount_xyz'], 8)}" rpy="{_fmt(mounts['head_cam_mount_rpy'], 8)}"/>
    </joint>
  </xacro:macro>
</robot>
""",
        encoding="utf-8",
    )

    def _ros2_ctrl_joints(side: str) -> str:
        return "\n".join(
            f"""      <joint name="{side}_joint_{i}">
        <command_interface name="position"/>
        <state_interface name="position"/>
        <state_interface name="velocity"/>
      </joint>"""
            for i in range(1, 8)
        )

    (ROS2_DESC_DIR / "urdf" / "rokae_ar5_bimanual.ros2_control.xacro").write_text(
        f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="rokae_ar5_bimanual_ros2_control" params="
    use_fake_hardware:=true
    left_robot_ip:=192.168.0.160
    right_robot_ip:=192.168.0.161
    local_ip:=192.168.0.100
  ">
    <ros2_control name="rokae_ar5_left_system" type="system">
      <hardware>
        <xacro:if value="${{use_fake_hardware}}">
          <plugin>mock_components/GenericSystem</plugin>
          <param name="state_following_offset">0.0</param>
        </xacro:if>
        <xacro:unless value="${{use_fake_hardware}}">
          <plugin>rokae_hardware/RokaeHardwareInterface7</plugin>
          <param name="robot_ip">${{left_robot_ip}}</param>
          <param name="local_ip">${{local_ip}}</param>
          <param name="xMate_type">AR5L</param>
        </xacro:unless>
      </hardware>
{_ros2_ctrl_joints('left')}
    </ros2_control>

    <ros2_control name="rokae_ar5_right_system" type="system">
      <hardware>
        <xacro:if value="${{use_fake_hardware}}">
          <plugin>mock_components/GenericSystem</plugin>
          <param name="state_following_offset">0.0</param>
        </xacro:if>
        <xacro:unless value="${{use_fake_hardware}}">
          <plugin>rokae_hardware/RokaeHardwareInterface7</plugin>
          <param name="robot_ip">${{right_robot_ip}}</param>
          <param name="local_ip">${{local_ip}}</param>
          <param name="xMate_type">AR5R</param>
        </xacro:unless>
      </hardware>
{_ros2_ctrl_joints('right')}
    </ros2_control>
  </xacro:macro>
</robot>
""",
        encoding="utf-8",
    )

    (ROS2_DESC_DIR / "urdf" / "rokae_ar5_bimanual.urdf.xacro").write_text(
        f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="rokae_ar5_bimanual">
  <xacro:arg name="use_fake_hardware" default="true"/>
  <xacro:arg name="left_robot_ip" default="192.168.0.160"/>
  <xacro:arg name="right_robot_ip" default="192.168.0.161"/>
  <xacro:arg name="local_ip" default="192.168.0.100"/>
  <xacro:arg name="left_mount_xyz" default="{_fmt(cfg['arms']['left']['mount_xyz'], 8)}"/>
  <xacro:arg name="left_mount_rpy" default="{_fmt(cfg['arms']['left']['mount_rpy'], 8)}"/>
  <xacro:arg name="right_mount_xyz" default="{_fmt(cfg['arms']['right']['mount_xyz'], 8)}"/>
  <xacro:arg name="right_mount_rpy" default="{_fmt(cfg['arms']['right']['mount_rpy'], 8)}"/>

  <xacro:include filename="$(find rokae_ar5_bimanual_description)/urdf/stand_macro.xacro"/>
  <xacro:include filename="$(find rokae_ar5_bimanual_description)/urdf/ar5_arm_macro.xacro"/>
  <xacro:include filename="$(find rokae_ar5_bimanual_description)/urdf/rokae_ar5_bimanual.ros2_control.xacro"/>

{_urdf_materials()}
  <link name="base_link"/>
  <xacro:rokae_ar5_stand parent="base_link"/>
  <xacro:rokae_ar5_left_arm parent="stand_pedestal" mount_xyz="$(arg left_mount_xyz)" mount_rpy="$(arg left_mount_rpy)"/>
  <xacro:rokae_ar5_right_arm parent="stand_pedestal" mount_xyz="$(arg right_mount_xyz)" mount_rpy="$(arg right_mount_rpy)"/>
  <xacro:rokae_ar5_bimanual_ros2_control
    use_fake_hardware="$(arg use_fake_hardware)"
    left_robot_ip="$(arg left_robot_ip)"
    right_robot_ip="$(arg right_robot_ip)"
    local_ip="$(arg local_ip)"/>
</robot>
""",
        encoding="utf-8",
    )

    (ROS2_DESC_DIR / "launch" / "display.launch.py").write_text(
        """from launch import LaunchDescription
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("rokae_ar5_bimanual_description")
    xacro_file = PathJoinSubstitution([pkg, "urdf", "rokae_ar5_bimanual.urdf.xacro"])
    rviz_cfg = PathJoinSubstitution([pkg, "rviz", "bimanual.rviz"])
    robot_description = {
        "robot_description": ParameterValue(
            Command([FindExecutable(name="xacro"), " ", xacro_file]),
            value_type=str,
        )
    }
    return LaunchDescription([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[robot_description],
            output="screen",
        ),
        Node(
            package="joint_state_publisher_gui",
            executable="joint_state_publisher_gui",
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", rviz_cfg],
            output="screen",
        ),
    ])
""",
        encoding="utf-8",
    )

    (ROS2_DESC_DIR / "rviz" / "bimanual.rviz").write_text(
        """Panels:
  - Class: rviz_common/Displays
    Name: Displays
Visualization Manager:
  Global Options:
    Fixed Frame: base_link
  Displays:
    - Class: rviz_default_plugins/Grid
      Name: Grid
      Enabled: true
    - Class: rviz_default_plugins/RobotModel
      Name: RobotModel
      Enabled: true
      Description Topic:
        Value: /robot_description
    - Class: rviz_default_plugins/TF
      Name: TF
      Enabled: true
""",
        encoding="utf-8",
    )

    # --- rokae_ar5_bimanual_moveit_config ---
    (ROS2_MOVEIT_DIR / "package.xml").write_text(
        """<?xml version="1.0"?>
<package format="3">
  <name>rokae_ar5_bimanual_moveit_config</name>
  <version>0.1.0</version>
  <description>MoveIt 2 bimanual planning configuration for ROKAE AR5.</description>
  <maintainer email="dev@example.com">User</maintainer>
  <license>Apache-2.0</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
  <exec_depend>rokae_ar5_bimanual_description</exec_depend>
  <exec_depend>moveit_ros_move_group</exec_depend>
  <exec_depend>moveit_ros_visualization</exec_depend>
  <exec_depend>controller_manager</exec_depend>
  <exec_depend>joint_state_broadcaster</exec_depend>
  <exec_depend>joint_trajectory_controller</exec_depend>
  <export><build_type>ament_cmake</build_type></export>
</package>
""",
        encoding="utf-8",
    )
    (ROS2_MOVEIT_DIR / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.8)
project(rokae_ar5_bimanual_moveit_config)
find_package(ament_cmake REQUIRED)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
ament_package()
""",
        encoding="utf-8",
    )

    home_q = keyframes["home"]
    t_pose_q = keyframes["t_pose"]
    all_jnames = [f"left_joint_{i}" for i in range(1, 8)] + [f"right_joint_{i}" for i in range(1, 8)]
    def _srdf_joints(idxs: range, vals: list[float]) -> str:
        return "\n".join(
            f'    <joint name="{all_jnames[i]}" value="{vals[i]:.6f}"/>' for i in idxs
        )

    disable_lines: list[str] = []
    for side in ("left", "right"):
        for l1, l2, reason in arms[side].srdf_disabled_pairs:
            disable_lines.append(
                f'  <disable_collisions link1="{side}_{l1}" link2="{side}_{l2}" reason="{reason}"/>'
            )
        seen_pairs = {(a, b) for a, b, _ in arms[side].srdf_disabled_pairs} | {(b, a) for a, b, _ in arms[side].srdf_disabled_pairs}
        if ("link_5", "link_7") not in seen_pairs:
            disable_lines.append(
                f'  <disable_collisions link1="{side}_link_5" link2="{side}_link_7" reason="Never"/>'
            )
        disable_lines.append(
            f'  <disable_collisions link1="stand_pedestal" link2="{side}_arm_base" reason="Adjacent"/>'
        )
        disable_lines.append(
            f'  <disable_collisions link1="stand_pedestal" link2="{side}_link_1" reason="Never"/>'
        )

    (ROS2_MOVEIT_DIR / "config" / "rokae_ar5_bimanual.srdf").write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<robot name="rokae_ar5_bimanual">
  <group name="left_arm">
    <chain base_link="left_arm_base" tip_link="left_tcp"/>
  </group>
  <group name="right_arm">
    <chain base_link="right_arm_base" tip_link="right_tcp"/>
  </group>
  <group name="dual_arms">
    <group name="left_arm"/>
    <group name="right_arm"/>
  </group>
  <group_state name="home" group="left_arm">
{_srdf_joints(range(0, 7), home_q)}
  </group_state>
  <group_state name="home" group="right_arm">
{_srdf_joints(range(7, 14), home_q)}
  </group_state>
  <group_state name="home" group="dual_arms">
{_srdf_joints(range(0, 14), home_q)}
  </group_state>
  <group_state name="t_pose" group="dual_arms">
{_srdf_joints(range(0, 14), t_pose_q)}
  </group_state>
  <virtual_joint name="world_joint" type="fixed" parent_frame="world" child_link="base_link"/>
{chr(10).join(disable_lines)}
</robot>
""",
        encoding="utf-8",
    )

    (ROS2_MOVEIT_DIR / "config" / "kinematics.yaml").write_text(
        """left_arm:
  kinematics_solver: kdl_kinematics_plugin/KDLKinematicsPlugin
  kinematics_solver_search_resolution: 0.005
  kinematics_solver_timeout: 0.05
right_arm:
  kinematics_solver: kdl_kinematics_plugin/KDLKinematicsPlugin
  kinematics_solver_search_resolution: 0.005
  kinematics_solver_timeout: 0.05
""",
        encoding="utf-8",
    )

    jl_data: dict[str, Any] = {
        "default_velocity_scaling_factor": 0.2,
        "default_acceleration_scaling_factor": 0.2,
        "joint_limits": {},
    }
    for side in ("left", "right"):
        for j in arms[side].joints:
            jl_data["joint_limits"][f"{side}_joint_{j.index}"] = {
                "has_velocity_limits": True,
                "max_velocity": round(j.velocity, 6),
                "has_acceleration_limits": False,
                "max_acceleration": 0.0,
            }
    (ROS2_MOVEIT_DIR / "config" / "joint_limits.yaml").write_text(
        yaml.safe_dump(jl_data, sort_keys=False), encoding="utf-8"
    )

    init_pos = {"initial_positions": {name: float(home_q[i]) for i, name in enumerate(all_jnames)}}
    (ROS2_MOVEIT_DIR / "config" / "initial_positions.yaml").write_text(
        yaml.safe_dump(init_pos, sort_keys=False), encoding="utf-8"
    )

    ros2_ctrl_yaml = {
        "controller_manager": {
            "ros__parameters": {
                "update_rate": 250,
                "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
                "left_arm_controller": {"type": "joint_trajectory_controller/JointTrajectoryController"},
                "right_arm_controller": {"type": "joint_trajectory_controller/JointTrajectoryController"},
            }
        },
        "left_arm_controller": {
            "ros__parameters": {
                "joints": [f"left_joint_{i}" for i in range(1, 8)],
                "command_interfaces": ["position"],
                "state_interfaces": ["position", "velocity"],
            }
        },
        "right_arm_controller": {
            "ros__parameters": {
                "joints": [f"right_joint_{i}" for i in range(1, 8)],
                "command_interfaces": ["position"],
                "state_interfaces": ["position", "velocity"],
            }
        },
    }
    (ROS2_MOVEIT_DIR / "config" / "ros2_controllers.yaml").write_text(
        yaml.safe_dump(ros2_ctrl_yaml, sort_keys=False), encoding="utf-8"
    )

    moveit_ctrl_yaml = {
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": {
            "controller_names": ["left_arm_controller", "right_arm_controller"],
            "left_arm_controller": {
                "type": "FollowJointTrajectory",
                "action_ns": "follow_joint_trajectory",
                "default": True,
                "joints": [f"left_joint_{i}" for i in range(1, 8)],
            },
            "right_arm_controller": {
                "type": "FollowJointTrajectory",
                "action_ns": "follow_joint_trajectory",
                "default": True,
                "joints": [f"right_joint_{i}" for i in range(1, 8)],
            },
        },
    }
    (ROS2_MOVEIT_DIR / "config" / "moveit_controllers.yaml").write_text(
        yaml.safe_dump(moveit_ctrl_yaml, sort_keys=False), encoding="utf-8"
    )

    (ROS2_MOVEIT_DIR / "launch" / "demo.launch.py").write_text(
        """from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_fake = LaunchConfiguration("use_fake_hardware")
    desc_pkg = FindPackageShare("rokae_ar5_bimanual_description")
    cfg_pkg = FindPackageShare("rokae_ar5_bimanual_moveit_config")
    xacro_file = PathJoinSubstitution([desc_pkg, "urdf", "rokae_ar5_bimanual.urdf.xacro"])
    srdf_file = PathJoinSubstitution([cfg_pkg, "config", "rokae_ar5_bimanual.srdf"])
    ctrl_yaml = PathJoinSubstitution([cfg_pkg, "config", "ros2_controllers.yaml"])

    robot_description = {
        "robot_description": ParameterValue(
            Command([
                FindExecutable(name="xacro"), " ", xacro_file,
                " use_fake_hardware:=", use_fake,
            ]),
            value_type=str,
        )
    }
    robot_description_semantic = {
        "robot_description_semantic": ParameterValue(
            Command(["cat ", srdf_file]),
            value_type=str,
        )
    }

    return LaunchDescription([
        DeclareLaunchArgument("use_fake_hardware", default_value="true"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[robot_description],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[robot_description, ctrl_yaml],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=["joint_state_broadcaster", "left_arm_controller", "right_arm_controller"],
            output="screen",
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[
                robot_description,
                robot_description_semantic,
                PathJoinSubstitution([cfg_pkg, "config", "kinematics.yaml"]),
                PathJoinSubstitution([cfg_pkg, "config", "joint_limits.yaml"]),
                PathJoinSubstitution([cfg_pkg, "config", "moveit_controllers.yaml"]),
            ],
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", PathJoinSubstitution([desc_pkg, "rviz", "bimanual.rviz"])],
            output="screen",
        ),
    ])
""",
        encoding="utf-8",
    )


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    arms = {
        side: parse_upstream_arm(side, cfg["arms"][side]["upstream_model"])
        for side in ("left", "right")
    }
    generate_stand_meshes(cfg["stand"])
    write_urdfs(cfg, arms)
    keyframes = write_mjcf_files(cfg, arms)
    write_ros2_packages(cfg, arms, keyframes)

    # Summary print
    model = mujoco.MjModel.from_xml_path(str(MJCF_DIR / "rokae_ar5_bimanual.xml"))
    data = mujoco.MjData(model)
    print(f"Generated assets for {cfg['robot_name']}: nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}")
    for kname in ("home", "t_pose", "photo_pose"):
        kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, kname)
        mujoco.mj_resetDataKeyframe(model, data, kid)
        mujoco.mj_forward(model, data)
        print(
            f"  keyframe {kname:10s}: ncon={data.ncon}, "
            f"L_tcp={np.round(data.site('left_tcp').xpos, 4)}, "
            f"R_tcp={np.round(data.site('right_tcp').xpos, 4)}"
        )


if __name__ == "__main__":
    main()
