"""cuRobo v0.9.0 bimanual IK and motion planner for ROKAE AR5."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from curobo._src.cost.cost_self_collision import SelfCollisionCost
from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
from curobo._src.geom.types import SceneCfg
from curobo._src.motion.motion_planner import MotionPlanner
from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.pose import Pose
from curobo._src.types.tool_pose import GoalToolPose

from .. import ALL_JOINT_NAMES, REPO_ROOT
from .scene import ObstacleBox, ObstacleSphere, default_tabletop_obstacles, to_curobo_scene
from .types import BimanualTarget, IKSolution, PlannedTrajectory, TargetPose

_DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "curobo" / "rokae_ar5_bimanual.yml"
_MIN_CUBOID_CACHE = 32
_MIN_MESH_CACHE = 16


def _load_portable_robot_dict(config_path: Path) -> dict[str, Any]:
  """Load a cuRobo robot YAML and resolve repo-relative paths from any cwd."""
  raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
  robot_dict = dict(raw["robot_cfg"]) if "robot_cfg" in raw else dict(raw)
  kin = dict(robot_dict["kinematics"])
  for key in ("urdf_path", "asset_root_path"):
    value = kin.get(key)
    if isinstance(value, str) and value and not Path(value).is_absolute():
      kin[key] = str((REPO_ROOT / value).resolve())
  robot_dict["kinematics"] = kin
  return robot_dict


def _to_collision_scene(
  boxes: Sequence[ObstacleBox],
  spheres: Sequence[ObstacleSphere],
) -> SceneCfg:
  """Convert obstacles into a SceneCfg supported by cuRobo v0.9.0 collision storage.

  SceneData drops Sphere entries during load_from_scene_cfg, so converting via
  get_collision_check_world() represents spheres as collision meshes.
  """
  return to_curobo_scene(boxes, spheres).get_collision_check_world()


def _quat_error_rad(target_wxyz: tuple[float, float, float, float], actual_wxyz: tuple[float, float, float, float]) -> float:
  q_t = np.asarray(target_wxyz, dtype=np.float64)
  q_a = np.asarray(actual_wxyz, dtype=np.float64)
  q_t = q_t / np.linalg.norm(q_t)
  q_a = q_a / np.linalg.norm(q_a)
  dot = float(np.clip(abs(np.dot(q_t, q_a)), -1.0, 1.0))
  return float(2.0 * np.arccos(dot))


class CuRoboBimanualPlanner:
  """GPU-accelerated bimanual IK, FK, self-collision, and motion planner."""

  def __init__(
    self,
    config_path: Path | None = None,
    boxes: Sequence[ObstacleBox] | None = None,
    spheres: Sequence[ObstacleSphere] = (),
    device: str = "cuda",
    use_cuda_graph: bool = True,
    interpolation_dt: float = 0.02,
    warmup: bool = True,
  ) -> None:
    resolved_cfg_path = _DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    if not resolved_cfg_path.is_absolute():
      resolved_cfg_path = (REPO_ROOT / resolved_cfg_path).resolve()

    robot_dict = _load_portable_robot_dict(resolved_cfg_path)
    initial_boxes = default_tabletop_obstacles() if boxes is None else list(boxes)
    scene_cfg = _to_collision_scene(initial_boxes, spheres)

    self._cuboid_cache = max(_MIN_CUBOID_CACHE, len(scene_cfg.cuboid or ()))
    self._mesh_cache = max(_MIN_MESH_CACHE, len(scene_cfg.mesh or ()))
    self._interpolation_dt = float(interpolation_dt)
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and torch_device.index is None:
      torch_device = torch.device("cuda", torch.cuda.current_device())
    self.device_cfg = DeviceCfg(device=torch_device)

    planner_cfg = MotionPlannerCfg.create(
      robot=robot_dict,
      scene_model=scene_cfg,
      collision_cache={"cuboid": self._cuboid_cache, "mesh": self._mesh_cache},
      device_cfg=self.device_cfg,
      use_cuda_graph=use_cuda_graph,
      interpolation_dt=self._interpolation_dt,
      self_collision_check=True,
    )
    self.planner = MotionPlanner(planner_cfg)

    planner_joints = list(self.planner.joint_names)
    canonical_joints = list(ALL_JOINT_NAMES)
    if set(planner_joints) != set(canonical_joints) or len(planner_joints) != len(canonical_joints):
      raise ValueError(
        f"Planner joint names {planner_joints} do not match ALL_JOINT_NAMES {canonical_joints}"
      )
    self._planner_to_all = np.array(
      [planner_joints.index(name) for name in canonical_joints], dtype=np.int64
    )
    self._all_to_planner = np.array(
      [canonical_joints.index(name) for name in planner_joints], dtype=np.int64
    )

    self._self_collision_cost = SelfCollisionCost(
      SelfCollisionCostCfg(
        weight=1.0,
        self_collision_kin_config=self.planner.kinematics.config.self_collision_config,
        store_pair_distance=False,
      )
    )
    self._self_collision_cost.setup_batch_tensors(1, 1)

    if warmup:
      self.planner.warmup(enable_graph=True, num_warmup_iterations=5)

  def _to_planner_joint_state(self, q_all: np.ndarray) -> JointState:
    arr = np.asarray(q_all, dtype=np.float32).reshape(-1)
    if arr.shape != (len(ALL_JOINT_NAMES),):
      raise ValueError(f"Expected 14-DOF joint vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
      raise ValueError("Joint vector contains non-finite values")
    q_planner = arr[self._all_to_planner]
    tensor = torch.as_tensor(
      q_planner, device=self.device_cfg.device, dtype=torch.float32
    ).view(1, -1).contiguous()
    return JointState.from_position(tensor, joint_names=list(self.planner.joint_names))

  def _from_planner_q(self, q_planner: torch.Tensor) -> np.ndarray:
    arr = q_planner.detach().cpu().numpy().reshape(len(ALL_JOINT_NAMES))
    return arr[self._planner_to_all].astype(np.float64, copy=True)

  def _target_to_goal(self, target: BimanualTarget) -> GoalToolPose:
    def _pose(tp: TargetPose) -> Pose:
      vals = list(tp.position) + list(tp.quaternion_wxyz)
      return Pose.from_list(vals, device_cfg=self.device_cfg)

    return GoalToolPose.from_poses(
      {"left_tcp": _pose(target.left), "right_tcp": _pose(target.right)},
      ordered_tool_frames=list(self.planner.tool_frames),
      num_goalset=1,
    )

  def _extract_trajectory(self, result: Any, solve_time_s: float) -> PlannedTrajectory:
    dof = len(ALL_JOINT_NAMES)
    if result is None:
      return PlannedTrajectory(
        positions=np.zeros((0, dof), dtype=np.float64),
        velocities=None,
        dt=self._interpolation_dt,
        success=False,
        status="planner returned None",
        solve_time_s=solve_time_s,
      )

    success = bool(torch.count_nonzero(result.success).item() > 0)
    traj = result.interpolated_trajectory
    if traj is None:
      return PlannedTrajectory(
        positions=np.zeros((0, dof), dtype=np.float64),
        velocities=None,
        dt=self._interpolation_dt,
        success=False,
        status="missing interpolated_trajectory",
        solve_time_s=solve_time_s,
      )

    pos_t = traj.position
    vel_t = traj.velocity
    last_tstep = result.interpolated_last_tstep
    if pos_t.ndim == 4:
      pos_t = pos_t[0, 0]
      vel_t = vel_t[0, 0] if vel_t is not None else None
    elif pos_t.ndim == 3:
      pos_t = pos_t[0]
      vel_t = vel_t[0] if vel_t is not None else None
    elif pos_t.ndim != 2:
      raise ValueError(f"Unexpected trajectory position shape: {tuple(pos_t.shape)}")

    if last_tstep is not None:
      valid_h = int(last_tstep.reshape(-1)[0].item())
      if 0 < valid_h <= pos_t.shape[0]:
        pos_t = pos_t[:valid_h]
        if vel_t is not None:
          vel_t = vel_t[:valid_h]

    dt = self._interpolation_dt
    if traj.dt is not None:
      dt_val = float(traj.dt.reshape(-1)[0].item())
      if dt_val > 0.0:
        dt = dt_val

    positions = pos_t.detach().cpu().numpy()[:, self._planner_to_all].astype(np.float64, copy=True)
    velocities = (
      None
      if vel_t is None
      else vel_t.detach().cpu().numpy()[:, self._planner_to_all].astype(np.float64, copy=True)
    )
    status = str(result.trajectory_source or ("ok" if success else "failed"))
    return PlannedTrajectory(
      positions=positions,
      velocities=velocities,
      dt=dt,
      success=success,
      status=status,
      solve_time_s=solve_time_s,
    )

  def update_obstacles(
    self,
    boxes: Sequence[ObstacleBox],
    spheres: Sequence[ObstacleSphere] = (),
  ) -> None:
    scene_cfg = _to_collision_scene(boxes, spheres)
    n_cuboids = len(scene_cfg.cuboid or ())
    n_meshes = len(scene_cfg.mesh or ())
    if n_cuboids > self._cuboid_cache:
      raise ValueError(f"Obstacle cuboid count {n_cuboids} exceeds cache {self._cuboid_cache}")
    if n_meshes > self._mesh_cache:
      raise ValueError(f"Obstacle sphere/mesh count {n_meshes} exceeds cache {self._mesh_cache}")
    self.planner.update_world(scene_cfg)

  def forward_kinematics(self, q: np.ndarray) -> dict[str, TargetPose]:
    js = self._to_planner_joint_state(q)
    poses = self.planner.compute_kinematics(js).tool_poses.to_dict()
    out: dict[str, TargetPose] = {}
    for frame in ("left_tcp", "right_tcp"):
      pos = poses[frame].position[0].detach().cpu().numpy().tolist()
      quat = poses[frame].quaternion[0].detach().cpu().numpy().tolist()
      out[frame] = TargetPose(
        position=(float(pos[0]), float(pos[1]), float(pos[2])),
        quaternion_wxyz=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
      )
    return out

  def check_self_collision(self, q: np.ndarray) -> bool:
    js = self._to_planner_joint_state(q)
    spheres = self.planner.compute_kinematics(js).robot_spheres
    dist = self._self_collision_cost.forward(spheres)
    return bool(float(dist.max().item()) > 0.0)

  def solve_ik(
    self,
    target: BimanualTarget,
    seed_q: np.ndarray | None = None,
  ) -> IKSolution:
    goal = self._target_to_goal(target)
    current_state = None if seed_q is None else self._to_planner_joint_state(seed_q)
    t0 = time.perf_counter()
    result = self.planner.ik_solver.solve_pose(
      goal,
      current_state=current_state,
      return_seeds=1,
    )
    solve_time_s = time.perf_counter() - t0
    q_all = self._from_planner_q(result.solution[0, 0])
    fk = self.forward_kinematics(q_all)
    left_pos_err = float(np.linalg.norm(np.asarray(fk["left_tcp"].position) - np.asarray(target.left.position)))
    right_pos_err = float(np.linalg.norm(np.asarray(fk["right_tcp"].position) - np.asarray(target.right.position)))
    left_rot_err = _quat_error_rad(target.left.quaternion_wxyz, fk["left_tcp"].quaternion_wxyz)
    right_rot_err = _quat_error_rad(target.right.quaternion_wxyz, fk["right_tcp"].quaternion_wxyz)
    success = bool(torch.count_nonzero(result.success).item() > 0)
    return IKSolution(
      success=success,
      q=q_all,
      left_pos_err_m=left_pos_err,
      right_pos_err_m=right_pos_err,
      left_rot_err_rad=left_rot_err,
      right_rot_err_rad=right_rot_err,
      solve_time_s=solve_time_s,
    )

  def plan_to_poses(
    self,
    current_q: np.ndarray,
    target: BimanualTarget,
    max_attempts: int = 20,
    enable_graph_attempt: int = 1,
    finetune_attempts: int = 1,
    outer_iterations: int = 1,
  ) -> PlannedTrajectory:
    current_state = self._to_planner_joint_state(current_q)
    goal = self._target_to_goal(target)
    t0 = time.perf_counter()
    result = self.planner.plan_pose(
      goal,
      current_state,
      max_attempts=max_attempts,
      enable_graph_attempt=enable_graph_attempt,
      finetune_attempts=finetune_attempts,
      outer_iterations=outer_iterations,
    )
    solve_time_s = time.perf_counter() - t0
    return self._extract_trajectory(result, solve_time_s)

  def plan_to_joints(
    self,
    current_q: np.ndarray,
    target_q: np.ndarray,
    max_attempts: int = 20,
    enable_graph_attempt: int = 1,
    finetune_attempts: int = 1,
  ) -> PlannedTrajectory:
    current_state = self._to_planner_joint_state(current_q)
    goal_state = self._to_planner_joint_state(target_q)
    t0 = time.perf_counter()
    result = self.planner.plan_cspace(
      goal_state,
      current_state,
      max_attempts=max_attempts,
      enable_graph_attempt=enable_graph_attempt,
      finetune_attempts=finetune_attempts,
    )
    solve_time_s = time.perf_counter() - t0
    return self._extract_trajectory(result, solve_time_s)

  def close(self) -> None:
    planner = getattr(self, "planner", None)
    if planner is not None:
      planner.destroy()

  def __enter__(self) -> "CuRoboBimanualPlanner":
    return self

  def __exit__(self, *exc: object) -> bool:
    self.close()
    return False
