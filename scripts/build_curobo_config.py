"""Build and audit the ROKAE AR5 bimanual cuRobo v0.9.0 robot configuration."""

from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import yaml
from curobo._src.cost.cost_self_collision import SelfCollisionCost
from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
from curobo._src.robot.kinematics.kinematics import Kinematics
from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.device_cfg import DeviceCfg
from curobo.robot_builder import RobotBuilder

from rokae_ar5_bimanual import (
  ALL_JOINT_NAMES,
  REPO_ROOT,
  bimanual_mjcf_path,
  bimanual_urdf_path,
)

SEED = 42
TOOL_FRAMES = ["left_tcp", "right_tcp"]
CLIP_LINKS = {
  "left_arm_base": ("z", 0.0),
  "right_arm_base": ("z", 0.0),
  "stand_pedestal": ("z", 0.0),
}
SRDF_PATH = (
  REPO_ROOT
  / "ros2"
  / "rokae_ar5_bimanual_moveit_config"
  / "config"
  / "rokae_ar5_bimanual.srdf"
)
DEFAULT_OUTPUT_PATH = REPO_ROOT / "config" / "curobo" / "rokae_ar5_bimanual.yml"
EXPLICIT_IGNORE_PAIRS = [("left_arm_base", "right_arm_base")]
PORTABLE_URDF_PATH = "assets/urdf/rokae_ar5_bimanual.urdf"
PORTABLE_ASSET_ROOT_PATH = "assets/urdf"


def _set_seed(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def _load_mjcf_keyframes() -> tuple[mujoco.MjModel, dict[str, np.ndarray]]:
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  qpos_indices = [int(model.jnt_qposadr[model.joint(name).id]) for name in ALL_JOINT_NAMES]
  keyframes: dict[str, np.ndarray] = {}
  for name in ("home", "t_pose", "photo_pose"):
    key = model.key(name)
    keyframes[name] = np.asarray([key.qpos[idx] for idx in qpos_indices], dtype=np.float64)
  return model, keyframes


def _load_srdf_ignore_map(srdf_path: Path) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
  tree = ET.parse(srdf_path)
  root = tree.getroot()
  pairs: list[tuple[str, str]] = []
  for elem in root.findall("disable_collisions"):
    pairs.append((elem.attrib["link1"], elem.attrib["link2"]))
  pairs.extend(EXPLICIT_IGNORE_PAIRS)

  ignore_map: dict[str, list[str]] = {}
  for link1, link2 in pairs:
    ignore_map.setdefault(link1, [])
    if link2 not in ignore_map[link1]:
      ignore_map[link1].append(link2)
  return ignore_map, pairs


def _pair_in_ignore(ignore_map: dict[str, list[str]], a: str, b: str) -> bool:
  return b in ignore_map.get(a, ()) or a in ignore_map.get(b, ())


def _quat_angle_rad(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> float:
  q1 = q1_wxyz / np.linalg.norm(q1_wxyz)
  q2 = q2_wxyz / np.linalg.norm(q2_wxyz)
  dot = float(np.clip(abs(np.dot(q1, q2)), -1.0, 1.0))
  return float(2.0 * np.arccos(dot))


def _resolve_robot_dict_for_runtime(raw_cfg: dict[str, Any]) -> dict[str, Any]:
  kin = dict(raw_cfg["robot_cfg"]["kinematics"] if "robot_cfg" in raw_cfg else raw_cfg["kinematics"])
  for key in ("urdf_path", "asset_root_path"):
    val = kin.get(key)
    if isinstance(val, str) and val and not Path(val).is_absolute():
      kin[key] = str((REPO_ROOT / val).resolve())
  return kin


def _build_cspace_from_kinematics(
  kinematics_dict: dict[str, Any],
  home_q: np.ndarray,
  device_cfg: DeviceCfg,
) -> dict[str, Any]:
  temp_dict = dict(kinematics_dict)
  temp_dict["urdf_path"] = str(bimanual_urdf_path().resolve())
  temp_dict["asset_root_path"] = str(bimanual_urdf_path().parent.resolve())
  temp_dict["load_meshes"] = False
  temp_cfg = KinematicsCfg.from_data_dict(temp_dict, device_cfg=device_cfg)
  cspace = temp_cfg.kinematics_config.cspace
  cspace_dict: dict[str, Any] = {}
  for k, v in vars(cspace).items():
    if k == "device_cfg":
      continue
    cspace_dict[k] = v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v

  joint_names = list(ALL_JOINT_NAMES)
  old_names = list(cspace_dict["joint_names"])
  if set(old_names) != set(joint_names):
    raise ValueError(f"Joint mismatch: cspace={old_names} vs ALL_JOINT_NAMES={joint_names}")
  perm = [old_names.index(name) for name in joint_names]
  cspace_dict["joint_names"] = joint_names
  cspace_dict["default_joint_position"] = [float(x) for x in home_q.tolist()]
  for key, val in list(cspace_dict.items()):
    if key in ("joint_names", "default_joint_position"):
      continue
    if isinstance(val, list) and len(val) == len(old_names):
      cspace_dict[key] = [val[i] for i in perm]
  return cspace_dict


def build_config(output_path: Path, sphere_density: float = 1.0, num_samples: int = 1000) -> None:
  _set_seed(SEED)
  device_cfg = DeviceCfg(device=torch.device("cuda", 0))
  _, keyframes = _load_mjcf_keyframes()
  srdf_ignore, srdf_pairs = _load_srdf_ignore_map(SRDF_PATH)

  urdf_path = bimanual_urdf_path()
  asset_root = urdf_path.parent
  builder = RobotBuilder(
    urdf_path=str(urdf_path),
    asset_path=str(asset_root),
    tool_frames=list(TOOL_FRAMES),
    device_cfg=device_cfg,
  )
  if builder._base_link != "base_link":
    raise ValueError(f"Expected base_link='base_link', got {builder._base_link!r}")

  builder.fit_collision_spheres(
    sphere_density=sphere_density,
    compute_metrics=True,
    clip_links=CLIP_LINKS,
  )

  neighbors_only = builder._create_neighbor_ignore_matrix()
  builder.compute_collision_matrix(
    prune_collisions=True,
    num_samples=num_samples,
    seed=SEED,
    custom_ignore=srdf_ignore,
  )
  # Ensure every SRDF + explicit pair is present (bidirectional check).
  for link1, link2 in srdf_pairs:
    if not _pair_in_ignore(builder._self_collision_ignore, link1, link2):
      builder.add_collision_ignore(link1, [link2])

  extra_pairs: list[tuple[str, str]] = []
  seen: set[tuple[str, str]] = set()
  for link1, targets in sorted(builder._self_collision_ignore.items()):
    for link2 in sorted(targets):
      pair = (min(link1, link2), max(link1, link2))
      if pair in seen:
        continue
      seen.add(pair)
      if not _pair_in_ignore(neighbors_only, link1, link2) and not _pair_in_ignore(
        srdf_ignore, link1, link2
      ):
        extra_pairs.append(pair)
  print(f"Total unique ignore pairs: {len(seen)}")
  print(f"Extra ignore pairs beyond neighbor+SRDF+explicit: {len(extra_pairs)}")
  for a, b in extra_pairs:
    print(f"  extra_ignore: {a} <-> {b}")

  loader_cfg = builder.build()
  builder.save(loader_cfg, str(output_path), include_cspace=False)

  raw_dict = yaml.safe_load(output_path.read_text(encoding="utf-8"))
  kin_dict = raw_dict["kinematics"]
  kin_dict["base_link"] = "base_link"
  kin_dict["tool_frames"] = list(TOOL_FRAMES)
  kin_dict["urdf_path"] = PORTABLE_URDF_PATH
  kin_dict["asset_root_path"] = PORTABLE_ASSET_ROOT_PATH
  kin_dict["cspace"] = _build_cspace_from_kinematics(kin_dict, keyframes["home"], device_cfg)

  # Wrap with robot_cfg to match cuRobo reference dual-arm configs.
  final_dict = {"robot_cfg": {"kinematics": kin_dict}}
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(yaml.safe_dump(final_dict, sort_keys=False), encoding="utf-8")
  print(f"Saved portable cuRobo config to {output_path}")


def audit_config(config_path: Path, num_fk_samples: int = 10) -> None:
  raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
  kin_dict = _resolve_robot_dict_for_runtime(raw_cfg)
  device_cfg = DeviceCfg(device=torch.device("cuda", 0))

  # 1. Verify portable paths and required SRDF + explicit ignore pairs.
  srdf_ignore, srdf_pairs = _load_srdf_ignore_map(SRDF_PATH)
  ignore_map = kin_dict["self_collision_ignore"]
  for link1, link2 in srdf_pairs:
    if not _pair_in_ignore(ignore_map, link1, link2):
      raise AssertionError(f"Missing self_collision_ignore pair: {link1} <-> {link2}")
  if kin_dict["cspace"]["joint_names"] != list(ALL_JOINT_NAMES):
    raise AssertionError("cspace.joint_names does not match ALL_JOINT_NAMES")

  # 2. Audit sphere counts and meter-scale radii.
  spheres_by_link = kin_dict["collision_spheres"]
  total_spheres = 0
  arm_radii: list[float] = []
  all_radii: list[float] = []
  print("\nSphere audit (meters):")
  for link_name, spheres in spheres_by_link.items():
    radii = [float(s["radius"]) for s in spheres]
    if not radii:
      raise AssertionError(f"Link {link_name} has 0 collision spheres")
    total_spheres += len(radii)
    all_radii.extend(radii)
    if link_name != "stand_pedestal":
      arm_radii.extend(radii)
    print(f"  {link_name:<18s}: n={len(radii):3d}, r=[{min(radii):.4f}, {max(radii):.4f}] m")
  print(
    f"  TOTAL={total_spheres}, all_r=[{min(all_radii):.4f}, {max(all_radii):.4f}] m, "
    f"arm_r=[{min(arm_radii):.4f}, {max(arm_radii):.4f}] m"
  )
  if max(all_radii) > 0.5 or min(all_radii) <= 0.0:
    raise AssertionError(
      f"Sphere radius out of valid meter range: [{min(all_radii)}, {max(all_radii)}]"
    )
  for link_name, spheres in spheres_by_link.items():
    if link_name == "stand_pedestal":
      continue
    link_max = max(float(s["radius"]) for s in spheres)
    if not (0.025 <= link_max <= 0.15):
      raise AssertionError(
        f"Arm link {link_name} max sphere radius {link_max:.4f} m outside [0.025, 0.15] m"
      )

  # 3. Verify FK parity vs MuJoCo across random valid 14-DOF poses.
  model, keyframes = _load_mjcf_keyframes()
  data = mujoco.MjData(model)
  qpos_indices = [int(model.jnt_qposadr[model.joint(name).id]) for name in ALL_JOINT_NAMES]
  jnt_low = np.array([model.jnt_range[model.joint(name).id, 0] for name in ALL_JOINT_NAMES])
  jnt_high = np.array([model.jnt_range[model.joint(name).id, 1] for name in ALL_JOINT_NAMES])

  robot_cfg = KinematicsCfg.from_data_dict(kin_dict, device_cfg=device_cfg)
  kin = Kinematics(robot_cfg)
  joint_names = list(robot_cfg.kinematics_config.joint_names)
  perm = [list(ALL_JOINT_NAMES).index(name) for name in joint_names]

  rng = np.random.default_rng(SEED)
  samples = [keyframes["home"], keyframes["t_pose"], keyframes["photo_pose"]]
  samples.extend(rng.uniform(jnt_low, jnt_high) for _ in range(num_fk_samples))

  max_pos_err = {frame: 0.0 for frame in TOOL_FRAMES}
  max_rot_err = {frame: 0.0 for frame in TOOL_FRAMES}
  for q_all in samples:
    q_curobo = torch.as_tensor(q_all[perm], device=device_cfg.device, dtype=torch.float32).view(1, -1)
    js = JointState.from_position(q_curobo, joint_names=joint_names)
    tool_poses = kin.compute_kinematics(js).tool_poses.to_dict()

    for idx, qpos_i in enumerate(qpos_indices):
      data.qpos[qpos_i] = q_all[idx]
    mujoco.mj_kinematics(model, data)

    for frame in TOOL_FRAMES:
      mj_pos = data.site(frame).xpos.copy()
      mj_mat = data.site(frame).xmat.reshape(3, 3)
      mj_quat = np.zeros(4, dtype=np.float64)
      mujoco.mju_mat2Quat(mj_quat, mj_mat.reshape(-1))
      cu_pos = tool_poses[frame].position[0].detach().cpu().numpy().astype(np.float64)
      cu_quat = tool_poses[frame].quaternion[0].detach().cpu().numpy().astype(np.float64)
      pos_err = float(np.linalg.norm(cu_pos - mj_pos))
      rot_err = _quat_angle_rad(cu_quat, mj_quat)
      max_pos_err[frame] = max(max_pos_err[frame], pos_err)
      max_rot_err[frame] = max(max_rot_err[frame], rot_err)

  print("\nFK parity vs MuJoCo (3 keyframes + 10 random poses):")
  for frame in TOOL_FRAMES:
    print(f"  {frame}: max_pos_err={max_pos_err[frame]:.3e} m, max_rot_err={max_rot_err[frame]:.3e} rad")
    if max_pos_err[frame] >= 1e-4 or max_rot_err[frame] >= 1e-3:
      raise AssertionError(
        f"FK parity failed for {frame}: pos={max_pos_err[frame]}, rot={max_rot_err[frame]}"
      )

  # 4. Verify zero self-collision on home, t_pose, photo_pose (and check cspace default == home).
  default_q = np.asarray(kin_dict["cspace"]["default_joint_position"], dtype=np.float64)
  if not np.allclose(default_q, keyframes["home"], atol=1e-6):
    raise AssertionError("cspace.default_joint_position does not match MJCF home keyframe")

  sc_cost = SelfCollisionCost(
    SelfCollisionCostCfg(
      weight=1.0,
      self_collision_kin_config=robot_cfg.self_collision_config,
      store_pair_distance=True,
    )
  )
  sc_cost.setup_batch_tensors(1, 1)
  print("\nKeyframe self-collision audit:")
  for name in ("home", "t_pose", "photo_pose"):
    q_curobo = torch.as_tensor(keyframes[name][perm], device=device_cfg.device, dtype=torch.float32).view(1, -1)
    spheres = kin.compute_kinematics(JointState.from_position(q_curobo, joint_names=joint_names)).robot_spheres
    dist = float(sc_cost.forward(spheres).max().item())
    pair_dists = sc_cost._pair_distance.view(-1)
    n_colliding = int(torch.count_nonzero(pair_dists > 0.0).item())
    print(f"  {name:<12s}: max_dist={dist:.6f} m, colliding_sphere_pairs={n_colliding}")
    if dist > 0.0 or n_colliding > 0:
      raise AssertionError(f"Keyframe {name} reports self-collision: max_dist={dist}, pairs={n_colliding}")

  # Quick sanity check that random poses actually trigger self-collision checks.
  rand_q = rng.uniform(jnt_low, jnt_high, size=(500, len(ALL_JOINT_NAMES)))
  rand_perm = torch.as_tensor(
    rand_q[:, perm], device=device_cfg.device, dtype=torch.float32
  ).contiguous()
  sc_cost_batch = SelfCollisionCost(
    SelfCollisionCostCfg(
      weight=1.0,
      self_collision_kin_config=robot_cfg.self_collision_config,
      store_pair_distance=False,
    )
  )
  sc_cost_batch.setup_batch_tensors(rand_perm.shape[0], 1)
  spheres_batch = kin.compute_kinematics(
    JointState.from_position(rand_perm, joint_names=joint_names)
  ).robot_spheres
  d_batch = sc_cost_batch.forward(spheres_batch).view(-1)
  n_rand_col = int(torch.count_nonzero(d_batch > 0.0).item())
  print(f"  random_500  : colliding_configs={n_rand_col}/500 (sanity check that self-collision is active)")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
  parser.add_argument("--sphere-density", type=float, default=1.0)
  parser.add_argument("--num-samples", type=int, default=1000)
  parser.add_argument("--audit-only", action="store_true")
  args = parser.parse_args()

  if not args.audit_only:
    build_config(args.output, sphere_density=args.sphere_density, num_samples=args.num_samples)
  audit_config(args.output)


if __name__ == "__main__":
  main()
