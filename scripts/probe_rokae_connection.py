#!/usr/bin/env python3
"""Read-only Ethernet probe for ROKAE AR5 via xCoreSDK-Python (never powers motors)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from rokae_ar5_bimanual import ALL_JOINT_NAMES, bimanual_mjcf_path, bimanual_urdf_path
from rokae_ar5_bimanual.control.backends import (
  RokaeConnectionCfg,
  RokaeXCoreBackend,
  _check_ec,
  _format_robot_info,
  load_xcoresdk_python,
)


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
  roll, pitch, yaw = rpy
  cr, sr = np.cos(roll), np.sin(roll)
  cp, sp = np.cos(pitch), np.sin(pitch)
  cy, sy = np.cos(yaw), np.sin(yaw)
  rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
  ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
  rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
  return rz @ ry @ rx


def _axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
  axis = axis / np.linalg.norm(axis)
  x, y, z = axis
  c = np.cos(angle)
  s = np.sin(angle)
  k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
  return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _urdf_fk(urdf_path: Path, q_map: dict[str, float]) -> dict[str, np.ndarray]:
  root = ET.parse(urdf_path).getroot()
  by_parent: dict[str, list[ET.Element]] = {}
  for joint in root.findall("joint"):
    parent = joint.find("parent").attrib["link"]  # type: ignore[union-attr]
    by_parent.setdefault(parent, []).append(joint)

  poses: dict[str, np.ndarray] = {"base_link": np.eye(4, dtype=np.float64)}
  stack = ["base_link"]
  while stack:
    parent = stack.pop()
    t_parent = poses[parent]
    for joint in by_parent.get(parent, []):
      child = joint.find("child").attrib["link"]  # type: ignore[union-attr]
      origin = joint.find("origin")
      t_origin = np.eye(4, dtype=np.float64)
      if origin is not None:
        xyz = [float(v) for v in origin.attrib.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()]
        t_origin[:3, :3] = _rpy_to_matrix((rpy[0], rpy[1], rpy[2]))
        t_origin[:3, 3] = xyz

      t_motion = np.eye(4, dtype=np.float64)
      if joint.attrib.get("type") in ("revolute", "continuous"):
        axis_el = joint.find("axis")
        axis_vals = (
          [float(v) for v in axis_el.attrib.get("xyz", "1 0 0").split()]
          if axis_el is not None
          else [1.0, 0.0, 0.0]
        )
        angle = q_map[joint.attrib["name"]]
        t_motion[:3, :3] = _axis_angle_to_matrix(np.asarray(axis_vals, dtype=np.float64), angle)

      poses[child] = t_parent @ t_origin @ t_motion
      stack.append(child)
  return {"left_tcp": poses["left_tcp"], "right_tcp": poses["right_tcp"]}


def _mujoco_fk(q: np.ndarray) -> dict[str, np.ndarray]:
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  data = mujoco.MjData(model)
  for name, val in zip(ALL_JOINT_NAMES, q, strict=True):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = float(val)
  mujoco.mj_forward(model, data)
  out: dict[str, np.ndarray] = {}
  for site_name in ("left_tcp", "right_tcp"):
    t = np.eye(4, dtype=np.float64)
    site = data.site(site_name)
    t[:3, :3] = site.xmat.reshape(3, 3)
    t[:3, 3] = site.xpos
    out[site_name] = t
  return out


def _rot_err_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
  cos_theta = float(np.clip((np.trace(r_a.T @ r_b) - 1.0) * 0.5, -1.0, 1.0))
  return float(np.degrees(np.arccos(cos_theta)))


def _probe_single_arm_read_only(
  ip: str,
  local_ip: str,
  sdk_dir: Path | None,
) -> dict[str, dict[str, Any]]:
  """Connect directly to one 7-axis ARM board in strict read-only mode."""
  sdk = load_xcoresdk_python(sdk_dir)
  robot = sdk.xMateErProRobot(ip, local_ip)
  try:
    ec: dict[str, Any] = {}
    info = robot.robotInfo(ec)
    _check_ec(ec, "robotInfo")
    ec = {}
    power = robot.powerState(ec)
    _check_ec(ec, "powerState")
    ec = {}
    op_mode = robot.operateMode(ec)
    _check_ec(ec, "operateMode")
    ec = {}
    op_state = robot.operationState(ec)
    _check_ec(ec, "operationState")
    ec = {}
    q = [float(v) for v in robot.jointPos(ec)]
    _check_ec(ec, "jointPos")
    ec = {}
    dq = [float(v) for v in robot.jointVel(ec)]
    _check_ec(ec, "jointVel")
    label = "bimanual" if len(q) == len(ALL_JOINT_NAMES) else "single_arm"
    return {
      label: {
        "robot_info": _format_robot_info(info),
        "power_state": str(power),
        "operate_mode": str(op_mode),
        "operation_state": str(op_state),
        "axis_count": len(q),
        "joint_pos": q,
        "joint_vel": dq,
      }
    }
  finally:
    try:
      robot.disconnectFromRobot({})
    except Exception:
      pass


def main() -> int:
  parser = argparse.ArgumentParser(
    description="Read-only ROKAE AR5 connection probe (never powers on motors)."
  )
  parser.add_argument("--ip", required=True, help="Controller IP (or left arm logical IP).")
  parser.add_argument("--local-ip", default="", help="Local NIC IP bound to robot subnet.")
  parser.add_argument(
    "--right-ip",
    default=None,
    help="Optional right arm logical IP; selects topology='dual_ip' when provided.",
  )
  parser.add_argument(
    "--right-local-ip",
    default=None,
    help="Optional local NIC IP bound to right arm subnet (defaults to --local-ip).",
  )
  parser.add_argument(
    "--side",
    choices=("auto", "left", "right"),
    default="auto",
    help="Optional arm label hint when probing a single 7-axis ARM board.",
  )
  parser.add_argument(
    "--sdk-dir",
    type=Path,
    default=None,
    help="Optional directory containing xCoreSDK_python .so.",
  )
  args = parser.parse_args()

  if args.right_ip:
    print(
      f"Probing ROKAE (dual_ip) left_ip={args.ip} (local={args.local_ip}) "
      f"right_ip={args.right_ip} (local={args.right_local_ip or args.local_ip}) read_only=True ..."
    )
    cfg = RokaeConnectionCfg(
      robot_ip=args.ip,
      local_ip=args.local_ip,
      topology="dual_ip",
      right_robot_ip=args.right_ip,
      right_local_ip=args.right_local_ip,
      read_only=True,
      sdk_dir=args.sdk_dir,
    )
    with RokaeXCoreBackend(cfg) as backend:
      diagnostics = backend.get_diagnostics()
  else:
    print(
      f"Probing ROKAE (single-endpoint read-only) ip={args.ip} "
      f"local_ip={args.local_ip} side={args.side} ..."
    )
    diagnostics = _probe_single_arm_read_only(args.ip, args.local_ip, args.sdk_dir)

  q_all: list[float] = []
  for label, info in diagnostics.items():
    display_label = f"{label} ({args.side})" if label == "single_arm" and args.side != "auto" else label
    print(f"\n[{display_label}]")
    print(f"  robotInfo:      {info['robot_info']}")
    print(f"  powerState:     {info['power_state']}")
    print(f"  operateMode:    {info['operate_mode']}")
    print(f"  operationState: {info['operation_state']}")
    print(f"  axis_count:     {info['axis_count']}")
    q_rad = np.asarray(info["joint_pos"], dtype=np.float64)
    dq_rad = np.asarray(info["joint_vel"], dtype=np.float64)
    print(f"  jointPos (rad): {np.round(q_rad, 5).tolist()}")
    print(f"  jointPos (deg): {np.round(np.degrees(q_rad), 2).tolist()}")
    print(f"  jointVel (rad/s): {np.round(dq_rad, 5).tolist()}")
    q_all.extend(info["joint_pos"])

  if len(q_all) == 7 and not args.right_ip:
    side_hint = args.side
    if side_hint == "auto":
      rtype = str(next(iter(diagnostics.values()))["robot_info"].get("type") or "")
      if "L" in rtype.upper():
        side_hint = "left"
      elif "R" in rtype.upper():
        side_hint = "right"
    if side_hint in ("left", "right"):
      q_full = np.zeros(len(ALL_JOINT_NAMES), dtype=np.float64)
      if side_hint == "left":
        q_full[:7] = q_all
      else:
        q_full[7:] = q_all
      tcp = f"{side_hint}_tcp"
      q_map = dict(zip(ALL_JOINT_NAMES, q_full, strict=True))
      fk_urdf = _urdf_fk(bimanual_urdf_path(), q_map)
      fk_mj = _mujoco_fk(q_full)
      pos_err_mm = float(np.linalg.norm(fk_urdf[tcp][:3, 3] - fk_mj[tcp][:3, 3]) * 1000.0)
      rot_err_deg = _rot_err_deg(fk_urdf[tcp][:3, :3], fk_mj[tcp][:3, :3])
      print(f"\n[Single-arm FK parity: {tcp}]")
      print(
        f"  urdf_xyz={np.round(fk_urdf[tcp][:3, 3], 4).tolist()} "
        f"mj_xyz={np.round(fk_mj[tcp][:3, 3], 4).tolist()} "
        f"pos_err={pos_err_mm:.4f} mm rot_err={rot_err_deg:.4f} deg"
      )
    print(
      "\n[Next step for dual-arm MAC cabinet]\n"
      "  This endpoint exposed 7 axes (one ARM board). For simultaneous dual-arm control,\n"
      "  connect Left arm B-LAN1 (192.168.1.160) and Right arm A-LAN2 (192.168.2.160), then run:\n"
      "    python scripts/probe_rokae_connection.py --ip 192.168.1.160 --local-ip 192.168.1.100 "
      "--right-ip 192.168.2.160 --right-local-ip 192.168.2.100"
    )
  elif len(q_all) == len(ALL_JOINT_NAMES):
    q_arr = np.asarray(q_all, dtype=np.float64)
    q_map = dict(zip(ALL_JOINT_NAMES, q_arr, strict=True))
    fk_urdf = _urdf_fk(bimanual_urdf_path(), q_map)
    fk_mj = _mujoco_fk(q_arr)
    print("\n[FK parity: URDF vs MuJoCo]")
    for tcp in ("left_tcp", "right_tcp"):
      pos_err_mm = float(np.linalg.norm(fk_urdf[tcp][:3, 3] - fk_mj[tcp][:3, 3]) * 1000.0)
      rot_err_deg = _rot_err_deg(fk_urdf[tcp][:3, :3], fk_mj[tcp][:3, :3])
      print(
        f"  {tcp}: urdf_xyz={np.round(fk_urdf[tcp][:3, 3], 4).tolist()} "
        f"mj_xyz={np.round(fk_mj[tcp][:3, 3], 4).tolist()} "
        f"pos_err={pos_err_mm:.4f} mm rot_err={rot_err_deg:.4f} deg"
      )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
