"""Integration and unit tests for cuRobo v0.9.0 planning, safety, and xCoreSDK backend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rokae_ar5_bimanual import ALL_JOINT_NAMES, bimanual_mjcf_path
from rokae_ar5_bimanual.control import (
  BimanualController,
  BimanualTarget,
  CuRoboBimanualPlanner,
  MujocoBimanualBackend,
  ObstacleBox,
  PlannedTrajectory,
  RokaeConnectionCfg,
  RokaeXCoreBackend,
  SafetyConfig,
  TargetPose,
  TrajectorySafetyGuard,
  default_tabletop_obstacles,
  load_xcoresdk_python,
)


def _keyframe_q(model: mujoco.MjModel, name: str) -> np.ndarray:
  kid = model.key(name).id
  return np.array(
    [model.key_qpos[kid][model.jnt_qposadr[model.joint(j).id]] for j in ALL_JOINT_NAMES],
    dtype=np.float64,
  )


def _forward_down_quat_wxyz() -> tuple[float, float, float, float]:
  z = np.array([1.0, 0.0, -1.0], dtype=np.float64)
  z /= np.linalg.norm(z)
  y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
  y = y - np.dot(y, z) * z
  y /= np.linalg.norm(y)
  x = np.cross(y, z)
  q_xyzw = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
  return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _quat_angle_rad(
  a: tuple[float, float, float, float],
  b: tuple[float, float, float, float],
) -> float:
  qa = np.asarray(a, dtype=np.float64)
  qb = np.asarray(b, dtype=np.float64)
  qa /= np.linalg.norm(qa)
  qb /= np.linalg.norm(qb)
  return float(2.0 * np.arccos(np.clip(abs(np.dot(qa, qb)), -1.0, 1.0)))


# ---------------------------------------------------------------------------
# 1. Vendor SDK import smoke test on this Ubuntu 24.04 Python 3.11 host
# ---------------------------------------------------------------------------


def test_xcoresdk_python_import_and_symbols() -> None:
  sdk = load_xcoresdk_python()
  for name in (
    "xMateErProRobot",
    "MoveAbsJCommand",
    "JointPosition",
    "OperateMode",
    "MotionControlMode",
    "RtControllerMode",
    "PowerState",
    "OperationState",
    "PyString",
    "motioncontrolRT",
  ):
    assert hasattr(sdk, name), f"Missing symbol {name} in xCoreSDK_python"
  assert hasattr(sdk.motioncontrolRT, "PyRTmotioncontrol7")


# ---------------------------------------------------------------------------
# 2. TrajectorySafetyGuard fail-fast checks and smooth velocity retiming
# ---------------------------------------------------------------------------


def test_safety_guard_validation_and_retiming() -> None:
  guard = TrajectorySafetyGuard()
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  q_home = _keyframe_q(model, "home")
  cfg = SafetyConfig(
    max_joint_vel_rad_s=0.40,
    max_step_rad=0.05,
    start_continuity_tol_rad=0.05,
    joint_margin_rad=0.01,
  )

  # Unsuccessful trajectory
  with pytest.raises(ValueError, match="unsuccessful"):
    guard.validate_and_retime(
      PlannedTrajectory(q_home[None, :], None, 0.02, False, "ik_fail", 0.01),
      q_home,
      cfg,
    )
  # Empty trajectory
  with pytest.raises(ValueError, match="shape"):
    guard.validate_and_retime(
      PlannedTrajectory(np.zeros((0, 14)), None, 0.02, True, "ok", 0.01),
      q_home,
      cfg,
    )
  # Non-finite values
  bad_nan = q_home[None, :].copy()
  bad_nan[0, 0] = np.nan
  with pytest.raises(ValueError, match="non-finite"):
    guard.validate_and_retime(
      PlannedTrajectory(bad_nan, None, 0.02, True, "ok", 0.01),
      q_home,
      cfg,
    )
  # Joint limit margin violation
  bad_lim = q_home[None, :].copy()
  bad_lim[0, 0] = guard.upper[0] - 0.001
  with pytest.raises(ValueError, match="joint limits"):
    guard.validate_and_retime(
      PlannedTrajectory(bad_lim, None, 0.02, True, "ok", 0.01),
      bad_lim[0],
      cfg,
    )
  # Start continuity jump
  bad_start = q_home[None, :].copy()
  bad_start[0, 0] += 0.20
  with pytest.raises(ValueError, match="start jump"):
    guard.validate_and_retime(
      PlannedTrajectory(bad_start, None, 0.02, True, "ok", 0.01),
      q_home,
      cfg,
    )
  # AR5-P-ZY wrist J6/J7 octagonal coupling envelope (strictly inside URDF +/-55 deg box)
  hard_cfg = SafetyConfig(joint_margin_rad=0.0)
  bad_left_wrist = q_home[None, :].copy()
  bad_left_wrist[0, ALL_JOINT_NAMES.index("left_joint_6")] = np.radians(-54.5)
  bad_left_wrist[0, ALL_JOINT_NAMES.index("left_joint_7")] = np.radians(-54.5)
  with pytest.raises(ValueError, match="wrist J6/J7 coupling"):
    guard.validate_and_retime(
      PlannedTrajectory(bad_left_wrist, None, 0.02, True, "ok", 0.01),
      bad_left_wrist[0],
      hard_cfg,
    )
  bad_right_wrist = q_home[None, :].copy()
  bad_right_wrist[0, ALL_JOINT_NAMES.index("right_joint_6")] = np.radians(-54.5)
  bad_right_wrist[0, ALL_JOINT_NAMES.index("right_joint_7")] = np.radians(54.5)
  with pytest.raises(ValueError, match="wrist J6/J7 coupling"):
    guard.validate_and_retime(
      PlannedTrajectory(bad_right_wrist, None, 0.02, True, "ok", 0.01),
      bad_right_wrist[0],
      hard_cfg,
    )
  # Margin check catches near-edge wrist pose strictly inside box margin ([-54.41, +54.41] deg)
  near_edge_wrist = q_home[None, :].copy()
  near_edge_wrist[0, ALL_JOINT_NAMES.index("left_joint_6")] = np.radians(-54.0)
  near_edge_wrist[0, ALL_JOINT_NAMES.index("left_joint_7")] = np.radians(-54.0)
  with pytest.raises(ValueError, match="wrist J6/J7 coupling"):
    guard.validate_and_retime(
      PlannedTrajectory(near_edge_wrist, None, 0.02, True, "ok", 0.01),
      near_edge_wrist[0],
      cfg,
    )
  ok_wrist = q_home[None, :].copy()
  ok_wrist[0, ALL_JOINT_NAMES.index("left_joint_6")] = np.radians(20.0)
  ok_wrist[0, ALL_JOINT_NAMES.index("left_joint_7")] = np.radians(-30.0)
  assert guard.validate_and_retime(
    PlannedTrajectory(ok_wrist, None, 0.02, True, "ok", 0.01),
    ok_wrist[0],
    cfg,
  ).success

  # Fast trajectory retiming check
  q_goal = q_home.copy()
  q_goal[0] += 0.40
  q_goal[7] -= 0.35
  fast_pos = np.linspace(q_home, q_goal, 10)  # dt=0.02 -> ~2.22 rad/s
  safe = guard.validate_and_retime(
    PlannedTrajectory(fast_pos, None, 0.02, True, "trajopt", 0.01),
    q_home,
    cfg,
  )
  assert safe.success
  assert safe.status == "trajopt_retimed"
  assert safe.positions.shape[0] > fast_pos.shape[0]
  np.testing.assert_allclose(safe.positions[0], q_home, atol=1e-12)
  np.testing.assert_allclose(safe.positions[-1], q_goal, atol=1e-12)
  peak_step = float(np.max(np.abs(np.diff(safe.positions, axis=0))))
  peak_vel = peak_step / safe.dt
  assert peak_vel <= cfg.max_joint_vel_rad_s + 1e-12
  assert peak_step <= cfg.max_step_rad + 1e-12
  assert safe.velocities is not None
  np.testing.assert_allclose(safe.velocities[0], 0.0, atol=1e-12)
  np.testing.assert_allclose(safe.velocities[-1], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. RokaeXCoreBackend unit tests with lightweight fake SDK module
# ---------------------------------------------------------------------------


def _make_fake_sdk(axis_count_by_ip: dict[str, int], fail_ec: int = 0) -> tuple[Any, list[dict[str, Any]]]:
  records: list[dict[str, Any]] = []

  class _FakeRT:
    def __init__(self, log: dict[str, Any]) -> None:
      self._log = log

    def setFilterLimit(self, enabled: bool, cutoff: float) -> bool:
      self._log["calls"].append(("setFilterLimit", enabled, cutoff))
      return True

    def setServoJoint(self, dt: float, lookahead: float, kp: float, ec: dict[str, Any]) -> None:
      self._log["calls"].append(("setServoJoint", dt, lookahead, kp))
      ec["ec"] = 0

    def startMove(self, mode: Any) -> None:
      self._log["calls"].append(("startMove", mode))

    def hasMotionError(self) -> bool:
      return False

    def sendCommand(self, cmd: Any) -> None:
      self._log["rt_cmds"].append(list(cmd.joints))

    def stopMove(self) -> None:
      self._log["calls"].append(("stopMove",))

    def stopServoJoint(self) -> None:
      self._log["calls"].append(("stopServoJoint",))

  class _FakeRobot:
    def __init__(self, remote_ip: str, local_ip: str = "") -> None:
      self.ip = remote_ip
      self.n = axis_count_by_ip[remote_ip]
      self.log: dict[str, Any] = {
        "ip": remote_ip,
        "local_ip": local_ip,
        "calls": [],
        "rt_cmds": [],
        "nrt_cmds": [],
      }
      records.append(self.log)
      self._rt = _FakeRT(self.log)

    def robotInfo(self, ec: dict[str, Any]) -> Any:
      ec["ec"] = fail_ec
      ec["message"] = "network connection" if fail_ec else ""
      return SimpleNamespace(id=f"id_{self.ip}", type="AR5", version="3.2.1", joint_num=self.n, mac="00:00")

    def powerState(self, ec: dict[str, Any]) -> str:
      ec["ec"] = 0
      return "on"

    def operateMode(self, ec: dict[str, Any]) -> str:
      ec["ec"] = 0
      return "automatic"

    def operationState(self, ec: dict[str, Any]) -> str:
      ec["ec"] = 0
      return "idle"

    def jointPos(self, ec: dict[str, Any]) -> list[float]:
      ec["ec"] = 0
      return [0.1 * i for i in range(self.n)]

    def jointVel(self, ec: dict[str, Any]) -> list[float]:
      ec["ec"] = 0
      return [0.0] * self.n

    def setOperateMode(self, mode: Any, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("setOperateMode", mode))
      ec["ec"] = 0

    def setRtNetworkTolerance(self, pct: int, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("setRtNetworkTolerance", pct))
      ec["ec"] = 0

    def setMotionControlMode(self, mode: Any, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("setMotionControlMode", mode))
      ec["ec"] = 0

    def setPowerState(self, on: bool, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("setPowerState", on))
      ec["ec"] = 0

    def getRtMotionController(self) -> _FakeRT:
      return self._rt

    def moveReset(self, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("moveReset",))
      ec["ec"] = 0

    def moveAppend(self, cmds: list[Any], cmd_id: Any, ec: dict[str, Any]) -> None:
      assert isinstance(cmd_id, _FakePyString)
      self.log["nrt_cmds"].extend(cmds)
      self.log["calls"].append(("moveAppend", len(cmds)))
      ec["ec"] = 0

    def moveStart(self, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("moveStart",))
      ec["ec"] = 0

    def stop(self, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("stop",))
      ec["ec"] = 0

    def disconnectFromRobot(self, ec: dict[str, Any]) -> None:
      self.log["calls"].append(("disconnectFromRobot",))
      ec["ec"] = 0

  class _FakePyString:
    pass

  class _FakeJointPosition:
    def __init__(self, joints: list[float]) -> None:
      self.joints = list(joints)

  class _FakeMoveAbsJCommand:
    def __init__(self, target: list[float], speed: float = -1.0, zone: float = -1.0) -> None:
      self.target = list(target)
      self.speed = speed
      self.zone = zone
      self.jointSpeed = 0.0

  fake_sdk = SimpleNamespace(
    xMateErProRobot=_FakeRobot,
    PyString=_FakePyString,
    JointPosition=_FakeJointPosition,
    MoveAbsJCommand=_FakeMoveAbsJCommand,
    OperateMode=SimpleNamespace(automatic="automatic"),
    MotionControlMode=SimpleNamespace(RtCommandMode="rt_mode", NrtCommandMode="nrt_mode"),
    RtControllerMode=SimpleNamespace(jointPosition="rt_jpos"),
    PowerState=SimpleNamespace(on="on"),
    OperationState=SimpleNamespace(idle="idle"),
  )
  return fake_sdk, records


def test_rokae_backend_single_and_dual_ip_modes() -> None:
  # 1. single_ip exposing 14 axes succeeds and sets RT tolerance BEFORE RtCommandMode.
  sdk14, rec14 = _make_fake_sdk({"10.0.0.10": 14})
  cfg14 = RokaeConnectionCfg(robot_ip="10.0.0.10", topology="single_ip", control_mode="rt")
  traj = PlannedTrajectory(
    positions=np.vstack([np.zeros(14), np.full(14, 0.01)]),
    velocities=None,
    dt=0.002,
    success=True,
    status="ok",
    solve_time_s=0.01,
  )
  with RokaeXCoreBackend(cfg14, sdk_module=sdk14) as backend:
    state = backend.read_state()
    assert state.q.shape == (14,)
    backend.execute_trajectory(traj)
  call_names = [c[0] for c in rec14[0]["calls"]]
  assert call_names.index("setRtNetworkTolerance") < call_names.index("setMotionControlMode")
  assert len(rec14[0]["rt_cmds"]) == 3
  assert len(rec14[0]["rt_cmds"][0]) == 14
  assert "stopMove" in call_names and "stopServoJoint" in call_names and "disconnectFromRobot" in call_names

  # 2. single_ip exposing only 7 axes fails loudly with dual_ip hint.
  sdk7, _ = _make_fake_sdk({"10.0.0.11": 7})
  cfg7 = RokaeConnectionCfg(robot_ip="10.0.0.11", topology="single_ip")
  with pytest.raises(RuntimeError, match="dual_ip"):
    RokaeXCoreBackend(cfg7, sdk_module=sdk7).connect()

  # 3. dual_ip 7+7 NRT mode with distinct dual-subnet local IPs sends MoveAbsJCommand with PyString to both arms.
  sdk_dual, rec_dual = _make_fake_sdk({"192.168.1.160": 7, "192.168.2.160": 7})
  cfg_dual = RokaeConnectionCfg(
    robot_ip="192.168.1.160",
    local_ip="192.168.1.100",
    right_robot_ip="192.168.2.160",
    right_local_ip="192.168.2.100",
    topology="dual_ip",
    control_mode="nrt",
  )
  with RokaeXCoreBackend(cfg_dual, sdk_module=sdk_dual) as backend:
    assert backend.read_state().q.shape == (14,)
    backend.execute_trajectory(traj)
  assert len(rec_dual) == 2
  assert rec_dual[0]["local_ip"] == "192.168.1.100"
  assert rec_dual[1]["local_ip"] == "192.168.2.100"
  # index 0 is the current start state, so NRT sends waypoint index 1 (final target).
  assert len(rec_dual[0]["nrt_cmds"]) == 1
  assert len(rec_dual[1]["nrt_cmds"]) == 1
  np.testing.assert_allclose(rec_dual[0]["nrt_cmds"][0].target, traj.positions[-1, :7])
  np.testing.assert_allclose(rec_dual[1]["nrt_cmds"][0].target, traj.positions[-1, 7:])

  # 4. read_only blocks execute_trajectory and never touches mode/power.
  sdk_ro, rec_ro = _make_fake_sdk({"10.0.0.10": 14})
  cfg_ro = RokaeConnectionCfg(robot_ip="10.0.0.10", topology="single_ip", read_only=True)
  with RokaeXCoreBackend(cfg_ro, sdk_module=sdk_ro) as backend:
    _ = backend.get_diagnostics()
    with pytest.raises(RuntimeError, match="read_only"):
      backend.execute_trajectory(traj)
  ro_calls = [c[0] for c in rec_ro[0]["calls"]]
  assert "setOperateMode" not in ro_calls and "setPowerState" not in ro_calls

  # 5. SDK error code ec=256 fails loudly.
  sdk_err, _ = _make_fake_sdk({"10.0.0.10": 14}, fail_ec=256)
  with pytest.raises(RuntimeError, match="ec=256"):
    RokaeXCoreBackend(cfg_ro, sdk_module=sdk_err).connect()


# ---------------------------------------------------------------------------
# 4. GPU cuRobo v0.9.0 planner + MuJoCo closed-loop verification
# ---------------------------------------------------------------------------


CENTER_BOX = ObstacleBox(
  name="center_box",
  center_xyz=(0.42, 0.0, 0.90),
  size_xyz=(0.16, 0.16, 0.30),
)


@pytest.fixture(scope="module")
def curobo_planner() -> CuRoboBimanualPlanner:
  planner = CuRoboBimanualPlanner(
    boxes=default_tabletop_obstacles() + [CENTER_BOX],
    use_cuda_graph=True,
    interpolation_dt=0.02,
    warmup=True,
  )
  yield planner
  planner.close()


def test_curobo_fk_parity_vs_mujoco(curobo_planner: CuRoboBimanualPlanner) -> None:
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  data = mujoco.MjData(model)
  guard = TrajectorySafetyGuard()
  qpos_idx = np.array(
    [model.jnt_qposadr[model.joint(j).id] for j in ALL_JOINT_NAMES],
    dtype=np.int64,
  )
  rng = np.random.default_rng(20261229)
  quat_mj = np.empty(4, dtype=np.float64)

  max_pos_err = 0.0
  max_rot_err = 0.0
  for _ in range(10):
    q = rng.uniform(guard.lower, guard.upper)
    data.qpos[qpos_idx] = q
    mujoco.mj_kinematics(model, data)
    fk = curobo_planner.forward_kinematics(q)
    for site_name in ("left_tcp", "right_tcp"):
      site = data.site(site_name)
      mujoco.mju_mat2Quat(quat_mj, site.xmat)
      pos_err = float(np.linalg.norm(np.asarray(fk[site_name].position) - site.xpos))
      rot_err = _quat_angle_rad(
        fk[site_name].quaternion_wxyz,
        (float(quat_mj[0]), float(quat_mj[1]), float(quat_mj[2]), float(quat_mj[3])),
      )
      max_pos_err = max(max_pos_err, pos_err)
      max_rot_err = max(max_rot_err, rot_err)

  assert max_pos_err < 1e-4, f"cuRobo vs MuJoCo FK pos error {max_pos_err:.3e} m"
  assert max_rot_err < 1e-3, f"cuRobo vs MuJoCo FK rot error {max_rot_err:.3e} rad"


@pytest.mark.parametrize("keyframe", ("home", "t_pose", "photo_pose"))
def test_curobo_keyframes_no_self_collision(
  curobo_planner: CuRoboBimanualPlanner, keyframe: str
) -> None:
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  q = _keyframe_q(model, keyframe)
  assert curobo_planner.check_self_collision(q) is False


def test_curobo_collision_free_ik_with_obstacle(curobo_planner: CuRoboBimanualPlanner) -> None:
  quat = _forward_down_quat_wxyz()
  target = BimanualTarget(
    left=TargetPose(position=(0.45, 0.20, 1.00), quaternion_wxyz=quat),
    right=TargetPose(position=(0.45, -0.20, 1.00), quaternion_wxyz=quat),
  )
  sol = curobo_planner.solve_ik(target)
  assert sol.success
  assert sol.left_pos_err_m < 5e-3
  assert sol.right_pos_err_m < 5e-3
  assert sol.left_rot_err_rad < 2e-2
  assert sol.right_rot_err_rad < 2e-2

  with MujocoBimanualBackend(extra_boxes=[CENTER_BOX]) as backend:
    qpos_idx = backend._qpos_idx
    backend.data.qpos[qpos_idx] = sol.q
    mujoco.mj_forward(backend.model, backend.data)
    assert int(backend.data.ncon) == 0


def test_curobo_controller_obstacle_avoidance_rollout(
  curobo_planner: CuRoboBimanualPlanner,
) -> None:
  quat = _forward_down_quat_wxyz()
  target = BimanualTarget(
    left=TargetPose(position=(0.45, 0.20, 1.00), quaternion_wxyz=quat),
    right=TargetPose(position=(0.45, -0.20, 1.00), quaternion_wxyz=quat),
  )
  safety_cfg = SafetyConfig(max_joint_vel_rad_s=0.50, max_step_rad=0.05)

  with MujocoBimanualBackend(extra_boxes=[CENTER_BOX]) as backend:
    controller = BimanualController(curobo_planner, backend, safety_cfg=safety_cfg)
    traj = controller.move_to_poses(target)
    assert traj.success
    peak_vel = float(np.max(np.abs(np.diff(traj.positions, axis=0))) / traj.dt)
    assert peak_vel <= safety_cfg.max_joint_vel_rad_s + 1e-12
    fk_end = curobo_planner.forward_kinematics(traj.positions[-1])
    assert np.linalg.norm(np.asarray(fk_end["left_tcp"].position) - np.asarray(target.left.position)) < 1e-2
    assert np.linalg.norm(np.asarray(fk_end["right_tcp"].position) - np.asarray(target.right.position)) < 1e-2
    assert int(backend.last_rollout_metrics["max_ncon"]) == 0

    ret_traj = controller.move_to_home()
    assert ret_traj.success
    assert int(backend.last_rollout_metrics["max_ncon"]) == 0
