#!/usr/bin/env python3
"""End-to-end cuRobo bimanual IK + obstacle-avoiding planning + execution demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rokae_ar5_bimanual import ALL_JOINT_NAMES, bimanual_mjcf_path
from rokae_ar5_bimanual.control import (
  BimanualController,
  BimanualTarget,
  CuRoboBimanualPlanner,
  MujocoBimanualBackend,
  ObstacleBox,
  RokaeConnectionCfg,
  RokaeXCoreBackend,
  SafetyConfig,
  TargetPose,
  default_tabletop_obstacles,
)


def _forward_down_quat_wxyz(
  z_dir: tuple[float, float, float] = (1.0, 0.0, -1.0),
  y_hint: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[float, float, float, float]:
  z = np.asarray(z_dir, dtype=np.float64)
  z = z / np.linalg.norm(z)
  y = np.asarray(y_hint, dtype=np.float64)
  y = y - np.dot(y, z) * z
  y = y / np.linalg.norm(y)
  x = np.cross(y, z)
  rot = np.column_stack([x, y, z])
  q_xyzw = Rotation.from_matrix(rot).as_quat()
  return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _home_q() -> np.ndarray:
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  key = model.key("home")
  return np.array(
    [key.qpos[model.jnt_qposadr[model.joint(name).id]] for name in ALL_JOINT_NAMES],
    dtype=np.float64,
  )


def _pos_err_mm(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
  return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) * 1000.0)


def main() -> int:
  parser = argparse.ArgumentParser(
    description="Run cuRobo v0.9.0 bimanual collision-free planning demo."
  )
  parser.add_argument("--backend", choices=("mujoco", "rokae"), default="mujoco")
  parser.add_argument("--render", action="store_true", help="Open passive MuJoCo viewer.")
  parser.add_argument(
    "--no-obstacle",
    action="store_true",
    help="Omit the central tabletop obstacle box.",
  )
  parser.add_argument("--max-vel", type=float, default=0.30, help="Max joint speed [rad/s].")
  parser.add_argument("--ip", default=None, help="ROKAE controller IP (or left arm logical IP).")
  parser.add_argument("--right-ip", default=None, help="Optional right arm logical IP (dual_ip).")
  parser.add_argument("--local-ip", default="", help="Local NIC IP bound to robot subnet.")
  parser.add_argument(
    "--right-local-ip",
    default=None,
    help="Optional local NIC IP bound to right arm subnet (defaults to --local-ip).",
  )
  parser.add_argument("--control-mode", choices=("rt", "nrt"), default="rt")
  parser.add_argument("--sdk-dir", type=Path, default=None)
  args = parser.parse_args()

  extra_boxes: list[ObstacleBox] = []
  if not args.no_obstacle:
    extra_boxes.append(
      ObstacleBox(
        name="center_box",
        center_xyz=(0.42, 0.0, 0.90),
        size_xyz=(0.16, 0.16, 0.30),
      )
    )
  planner_boxes = default_tabletop_obstacles() + extra_boxes

  quat_fd = _forward_down_quat_wxyz()
  target_a = BimanualTarget(
    left=TargetPose(position=(0.45, 0.20, 1.00), quaternion_wxyz=quat_fd),
    right=TargetPose(position=(0.45, -0.20, 1.00), quaternion_wxyz=quat_fd),
  )
  target_b = BimanualTarget(
    left=TargetPose(position=(0.40, 0.28, 1.08), quaternion_wxyz=quat_fd),
    right=TargetPose(position=(0.40, -0.28, 1.08), quaternion_wxyz=quat_fd),
  )
  q_home = _home_q()

  if args.backend == "mujoco":
    backend = MujocoBimanualBackend(extra_boxes=extra_boxes, render=args.render)
  else:
    if not args.ip:
      raise SystemExit("--ip is required when --backend rokae")
    topology = "dual_ip" if args.right_ip else "single_ip"
    cfg = RokaeConnectionCfg(
      robot_ip=args.ip,
      local_ip=args.local_ip,
      topology=topology,
      right_robot_ip=args.right_ip,
      right_local_ip=args.right_local_ip,
      control_mode=args.control_mode,
      sdk_dir=args.sdk_dir,
    )
    backend = RokaeXCoreBackend(cfg)

  safety_cfg = SafetyConfig(max_joint_vel_rad_s=args.max_vel)
  print(
    f"Initializing cuRobo planner (obstacles={[b.name for b in planner_boxes]}, "
    f"backend={args.backend}, max_vel={args.max_vel:.2f} rad/s)..."
  )

  with CuRoboBimanualPlanner(boxes=planner_boxes, warmup=True) as planner, backend:
    controller = BimanualController(planner, backend, safety_cfg=safety_cfg)

    # Quick standalone IK probe.
    ik_a = planner.solve_ik(target_a, seed_q=backend.read_state().q)
    print(
      f"[IK target_A] ok={ik_a.success} time={ik_a.solve_time_s*1000:.1f} ms "
      f"L_err={ik_a.left_pos_err_m*1000:.3f} mm R_err={ik_a.right_pos_err_m*1000:.3f} mm"
    )
    if not ik_a.success:
      raise RuntimeError("IK failed for target_A")

    legs: list[tuple[str, BimanualTarget | None]] = [
      ("home -> target_A", target_a),
      ("target_A -> target_B", target_b),
      ("target_B -> home", None),
    ]

    for leg_name, target in legs:
      if target is not None:
        traj = controller.move_to_poses(target)
        fk_end = planner.forward_kinematics(traj.positions[-1])
        plan_l_mm = _pos_err_mm(fk_end["left_tcp"].position, target.left.position)
        plan_r_mm = _pos_err_mm(fk_end["right_tcp"].position, target.right.position)
      else:
        traj = controller.move_to_home()
        fk_end = planner.forward_kinematics(traj.positions[-1])
        fk_home = planner.forward_kinematics(q_home)
        plan_l_mm = _pos_err_mm(fk_end["left_tcp"].position, fk_home["left_tcp"].position)
        plan_r_mm = _pos_err_mm(fk_end["right_tcp"].position, fk_home["right_tcp"].position)

      peak_vel = float(np.max(np.abs(np.diff(traj.positions, axis=0))) / traj.dt)
      dur_s = (traj.positions.shape[0] - 1) * traj.dt
      extra = ""
      if isinstance(backend, MujocoBimanualBackend):
        m = backend.last_rollout_metrics
        tcp = backend.tcp_poses()
        if target is not None:
          mj_l_mm = _pos_err_mm(tcp["left_tcp"].position, target.left.position)
          mj_r_mm = _pos_err_mm(tcp["right_tcp"].position, target.right.position)
          mj_err = f"mj_tcp_err=({mj_l_mm:.1f}, {mj_r_mm:.1f}) mm"
        else:
          mj_err = f"final_q_err={m['final_err_rad']:.4f} rad"
        extra = f" max_ncon={m['max_ncon']} {mj_err}"

      print(
        f"[{leg_name}] status={traj.status} steps={traj.positions.shape[0]} "
        f"dur={dur_s:.2f} s solve={traj.solve_time_s*1000:.1f} ms "
        f"peak_vel={peak_vel:.3f} rad/s plan_tcp_err=({plan_l_mm:.3f}, {plan_r_mm:.3f}) mm{extra}"
      )

  print("Demo completed successfully.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
