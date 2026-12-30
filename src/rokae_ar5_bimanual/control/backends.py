"""Dual-arm simulation (MuJoCo) and physical hardware (xCoreSDK-Python) backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Literal, Protocol, runtime_checkable

import mujoco
import numpy as np

from .. import ALL_JOINT_NAMES, REPO_ROOT, scene_mjcf_path
from .scene import ObstacleBox, ObstacleSphere
from .types import NUM_JOINTS, PlannedTrajectory, RobotState, TargetPose

DEFAULT_SDK_DIR: Path = REPO_ROOT / "third_party" / "xCoreSDK_python" / "Release" / "linux"


@runtime_checkable
class DualArmBackend(Protocol):
  """Common lifecycle and execution protocol for simulation and physical backends."""

  def connect(self) -> None: ...
  def read_state(self) -> RobotState: ...
  def execute_trajectory(self, traj: PlannedTrajectory) -> None: ...
  def stop(self) -> None: ...
  def close(self) -> None: ...
  def __enter__(self) -> DualArmBackend: ...
  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...


class MujocoBimanualBackend:
  """500 Hz MuJoCo tabletop physics backend sharing the repository MJCF."""

  def __init__(
    self,
    extra_boxes: Sequence[ObstacleBox] = (),
    extra_spheres: Sequence[ObstacleSphere] = (),
    render: bool = False,
    settle_s: float = 0.20,
  ) -> None:
    if not np.isfinite(settle_s) or settle_s < 0.0:
      raise ValueError(f"settle_s must be finite and >= 0, got {settle_s}")
    self.render = bool(render)
    self.settle_s = float(settle_s)
    self._stop_requested = False
    self._viewer: Any = None
    self._connected = False
    self.last_rollout_metrics: dict[str, float | int] = {
      "max_ncon": 0,
      "max_tracking_err_rad": 0.0,
      "final_err_rad": 0.0,
      "sim_time_s": 0.0,
    }

    spec = mujoco.MjSpec.from_file(str(scene_mjcf_path()))
    for box in extra_boxes:
      geom = spec.worldbody.add_geom()
      geom.name = box.name
      geom.type = mujoco.mjtGeom.mjGEOM_BOX
      geom.pos = list(box.center_xyz)
      geom.quat = list(box.quaternion_wxyz)
      # ObstacleBox stores FULL edge lengths; MuJoCo box geom size takes HALF-extents.
      geom.size = [dim / 2.0 for dim in box.size_xyz]
      geom.contype = 1
      geom.conaffinity = 1
      geom.rgba = [0.85, 0.32, 0.22, 0.9]
    for sph in extra_spheres:
      geom = spec.worldbody.add_geom()
      geom.name = sph.name
      geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
      geom.pos = list(sph.center_xyz)
      geom.size = [sph.radius, 0.0, 0.0]
      geom.contype = 1
      geom.conaffinity = 1
      geom.rgba = [0.22, 0.62, 0.85, 0.9]

    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    self._qpos_idx = np.array(
      [self.model.jnt_qposadr[self.model.joint(name).id] for name in ALL_JOINT_NAMES],
      dtype=np.int64,
    )
    self._qvel_idx = np.array(
      [self.model.jnt_dofadr[self.model.joint(name).id] for name in ALL_JOINT_NAMES],
      dtype=np.int64,
    )
    self._act_idx = np.array(
      [self.model.actuator(f"{name}_ctrl").id for name in ALL_JOINT_NAMES],
      dtype=np.int64,
    )

    home_id = self.model.key("home").id
    mujoco.mj_resetDataKeyframe(self.model, self.data, home_id)
    mujoco.mj_forward(self.model, self.data)

  def connect(self) -> None:
    self._stop_requested = False
    self._connected = True
    if self.render and self._viewer is None:
      import mujoco.viewer

      self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

  def read_state(self) -> RobotState:
    return RobotState(
      q=self.data.qpos[self._qpos_idx].copy(),
      dq=self.data.qvel[self._qvel_idx].copy(),
      timestamp=float(self.data.time),
    )

  def tcp_poses(self) -> dict[str, TargetPose]:
    """Return current world-frame TCP poses for left_tcp and right_tcp."""
    poses: dict[str, TargetPose] = {}
    quat = np.empty(4, dtype=np.float64)
    for site_name in ("left_tcp", "right_tcp"):
      site = self.data.site(site_name)
      mujoco.mju_mat2Quat(quat, site.xmat)
      poses[site_name] = TargetPose(
        position=(float(site.xpos[0]), float(site.xpos[1]), float(site.xpos[2])),
        quaternion_wxyz=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
      )
    return poses

  def execute_trajectory(self, traj: PlannedTrajectory) -> None:
    if not traj.success:
      raise ValueError(f"Cannot execute unsuccessful trajectory: status={traj.status!r}")
    pos = np.asarray(traj.positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != NUM_JOINTS or pos.shape[0] == 0:
      raise ValueError(f"Expected trajectory shape (T, {NUM_JOINTS}), got {pos.shape}")
    if not np.all(np.isfinite(pos)):
      raise ValueError("Trajectory positions contain non-finite values")
    if not np.isfinite(traj.dt) or traj.dt <= 0.0:
      raise ValueError(f"Trajectory dt must be finite and > 0, got {traj.dt}")

    self._stop_requested = False
    sim_dt = float(self.model.opt.timestep)
    t_start = float(self.data.time)
    traj_duration = (pos.shape[0] - 1) * traj.dt
    total_duration = traj_duration + self.settle_s
    max_steps = int(np.ceil(total_duration / sim_dt))
    sync_every = max(1, int(round(0.016 / sim_dt)))

    max_ncon = 0
    max_err = 0.0
    for step in range(max_steps + 1):
      if self._stop_requested:
        break
      t = step * sim_dt
      if pos.shape[0] > 1 and t < traj_duration:
        u = t / traj.dt
        i0 = min(int(np.floor(u)), pos.shape[0] - 2)
        alpha = u - i0
        q_cmd = (1.0 - alpha) * pos[i0] + alpha * pos[i0 + 1]
      else:
        q_cmd = pos[-1]
      self.data.ctrl[self._act_idx] = q_cmd
      mujoco.mj_step(self.model, self.data)

      max_ncon = max(max_ncon, int(self.data.ncon))
      err = float(np.max(np.abs(self.data.qpos[self._qpos_idx] - q_cmd)))
      if err > max_err:
        max_err = err

      if self._viewer is not None and (step % sync_every == 0 or step == max_steps):
        if not self._viewer.is_running():
          break
        self._viewer.sync()

    final_err = float(np.max(np.abs(self.data.qpos[self._qpos_idx] - pos[-1])))
    self.last_rollout_metrics = {
      "max_ncon": max_ncon,
      "max_tracking_err_rad": max_err,
      "final_err_rad": final_err,
      "sim_time_s": float(self.data.time - t_start),
    }

  def stop(self) -> None:
    self._stop_requested = True

  def close(self) -> None:
    self._stop_requested = True
    if self._viewer is not None:
      self._viewer.close()
      self._viewer = None
    self._connected = False

  def __enter__(self) -> MujocoBimanualBackend:
    self.connect()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.close()


@dataclass(frozen=True)
class RokaeConnectionCfg:
  """Connection and control parameters for ROKAE xCoreSDK-Python."""

  robot_ip: str
  local_ip: str = ""
  topology: Literal["single_ip", "dual_ip"] = "single_ip"
  right_robot_ip: str | None = None
  right_local_ip: str | None = None
  control_mode: Literal["rt", "nrt"] = "rt"
  read_only: bool = False
  sdk_dir: Path | None = None
  rt_network_tolerance_pct: int = 10
  rt_dt_s: float = 0.001
  servo_lookahead_s: float = 0.10
  servo_kp: float = 200.0
  filter_cutoff_hz: float = 20.0
  nrt_joint_speed_frac: float = 0.15
  nrt_zone_mm: float = 5.0

  def __post_init__(self) -> None:
    if not self.robot_ip:
      raise ValueError("robot_ip must be non-empty")
    if self.topology not in ("single_ip", "dual_ip"):
      raise ValueError(f"topology must be 'single_ip' or 'dual_ip', got {self.topology!r}")
    if self.topology == "dual_ip" and not self.right_robot_ip:
      raise ValueError("right_robot_ip is required when topology='dual_ip'")
    if self.control_mode not in ("rt", "nrt"):
      raise ValueError(f"control_mode must be 'rt' or 'nrt', got {self.control_mode!r}")
    if not (0 <= self.rt_network_tolerance_pct <= 100):
      raise ValueError(
        f"rt_network_tolerance_pct must be in [0, 100], got {self.rt_network_tolerance_pct}"
      )
    if not np.isfinite(self.rt_dt_s) or self.rt_dt_s <= 0.0:
      raise ValueError(f"rt_dt_s must be finite and > 0, got {self.rt_dt_s}")
    if not np.isfinite(self.servo_lookahead_s) or self.servo_lookahead_s <= 0.0:
      raise ValueError(f"servo_lookahead_s must be finite and > 0, got {self.servo_lookahead_s}")
    if not np.isfinite(self.servo_kp) or self.servo_kp <= 0.0:
      raise ValueError(f"servo_kp must be finite and > 0, got {self.servo_kp}")
    if not np.isfinite(self.filter_cutoff_hz) or not (0.0 < self.filter_cutoff_hz <= 1000.0):
      raise ValueError(
        f"filter_cutoff_hz must be in (0, 1000], got {self.filter_cutoff_hz}"
      )
    if not np.isfinite(self.nrt_joint_speed_frac) or not (
      0.0 < self.nrt_joint_speed_frac <= 1.0
    ):
      raise ValueError(
        f"nrt_joint_speed_frac must be in (0, 1], got {self.nrt_joint_speed_frac}"
      )
    if not np.isfinite(self.nrt_zone_mm) or self.nrt_zone_mm < 0.0:
      raise ValueError(f"nrt_zone_mm must be finite and >= 0, got {self.nrt_zone_mm}")


def load_xcoresdk_python(sdk_dir: Path | None = None) -> Any:
  """Import xCoreSDK_python from sdk_dir, ROKAE_SDK_PATH, or default repo vendor dir."""
  if sdk_dir is not None:
    target_dir = Path(sdk_dir).resolve()
    source_label = "sdk_dir"
  elif os.environ.get("ROKAE_SDK_PATH"):
    target_dir = Path(os.environ["ROKAE_SDK_PATH"]).resolve()
    source_label = "ROKAE_SDK_PATH"
  else:
    target_dir = DEFAULT_SDK_DIR.resolve()
    source_label = "default vendor path"

  if not target_dir.is_dir():
    raise ImportError(
      f"xCoreSDK_python directory from {source_label} does not exist: {target_dir}. "
      f"Set ROKAE_SDK_PATH or pass sdk_dir pointing to the directory containing "
      f"xCoreSDK_python.cpython-*.so."
    )
  target_str = str(target_dir)
  if target_str not in sys.path:
    sys.path.insert(0, target_str)
  try:
    return importlib.import_module("xCoreSDK_python")
  except ImportError as exc:
    raise ImportError(
      f"Failed to import xCoreSDK_python from {target_dir} ({source_label}). "
      f"Verify the matching Python {sys.version_info.major}.{sys.version_info.minor} "
      f".so exists in that directory or set ROKAE_SDK_PATH."
    ) from exc


def _check_ec(ec: dict[str, Any], action: str) -> None:
  code = int(ec.get("ec", 0))
  if code != 0:
    msg = ec.get("message", "")
    raise RuntimeError(f"ROKAE SDK {action} failed (ec={code}): {msg}")


def _format_robot_info(info: Any) -> dict[str, Any]:
  return {
    "id": getattr(info, "id", None),
    "type": getattr(info, "type", None),
    "version": getattr(info, "version", None),
    "joint_num": getattr(info, "joint_num", None),
    "mac": getattr(info, "mac", None),
  }


def _resample_linear(positions: np.ndarray, src_dt: float, dst_dt: float) -> np.ndarray:
  if positions.shape[0] <= 1:
    return positions.copy()
  total_t = (positions.shape[0] - 1) * src_dt
  n_out = max(2, int(np.round(total_t / dst_dt)) + 1)
  t_src = np.arange(positions.shape[0], dtype=np.float64) * src_dt
  t_dst = np.linspace(0.0, total_t, n_out, dtype=np.float64)
  out = np.empty((n_out, positions.shape[1]), dtype=np.float64)
  for j in range(positions.shape[1]):
    out[:, j] = np.interp(t_dst, t_src, positions[:, j])
  out[0] = positions[0]
  out[-1] = positions[-1]
  return out


class RokaeXCoreBackend:
  """Physical ROKAE AR5 backend supporting single-IP (14-axis) and dual-IP (7+7) handles."""

  def __init__(self, cfg: RokaeConnectionCfg, sdk_module: Any = None) -> None:
    self.cfg = cfg
    self._sdk = sdk_module
    self._robots: list[Any] = []
    self._rt_controllers: list[Any] = []
    self._single_14dof = False
    self._connected = False
    self._abort = threading.Event()
    self._prev_sigint: Any = None
    self._prev_sigterm: Any = None
    self._signals_installed = False

  def _require_sdk(self) -> Any:
    if self._sdk is None:
      self._sdk = load_xcoresdk_python(self.cfg.sdk_dir)
    return self._sdk

  def _install_signal_handlers(self) -> None:
    if self._signals_installed or threading.current_thread() is not threading.main_thread():
      return

    def _on_signal(signum: int, frame: Any) -> None:
      self._abort.set()

    self._prev_sigint = signal.getsignal(signal.SIGINT)
    self._prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    self._signals_installed = True

  def _restore_signal_handlers(self) -> None:
    if not self._signals_installed or threading.current_thread() is not threading.main_thread():
      return
    signal.signal(signal.SIGINT, self._prev_sigint)
    signal.signal(signal.SIGTERM, self._prev_sigterm)
    self._prev_sigint = None
    self._prev_sigterm = None
    self._signals_installed = False

  def _disconnect_handles(self, handles: Sequence[Any]) -> None:
    for robot in handles:
      try:
        ec: dict[str, Any] = {}
        robot.disconnectFromRobot(ec)
      except Exception:
        pass

  def connect(self) -> None:
    if self._connected:
      return
    sdk = self._require_sdk()
    self._abort.clear()

    if self.cfg.topology == "single_ip":
      robot = sdk.xMateErProRobot(self.cfg.robot_ip, self.cfg.local_ip)
      try:
        ec: dict[str, Any] = {}
        info = robot.robotInfo(ec)
        _check_ec(ec, "robotInfo")
        ec = {}
        q = list(robot.jointPos(ec))
        _check_ec(ec, "jointPos")
      except Exception:
        self._disconnect_handles([robot])
        raise

      info_dict = _format_robot_info(info)
      if len(q) == NUM_JOINTS:
        self._robots = [robot]
        self._single_14dof = True
      elif len(q) == 7:
        self._disconnect_handles([robot])
        raise RuntimeError(
          f"Connected to {self.cfg.robot_ip} with topology='single_ip', but xCoreSDK-Python "
          f"exposed only 7 axes (single arm), not 14. robotInfo={info_dict}. "
          f"Pass the second arm's logical IP with topology='dual_ip' (--right-ip <ip>)."
        )
      else:
        self._disconnect_handles([robot])
        raise RuntimeError(
          f"Unexpected joint count {len(q)} on {self.cfg.robot_ip}; expected 14 or 7. "
          f"robotInfo={info_dict}"
        )
    else:
      assert self.cfg.right_robot_ip is not None
      left = sdk.xMateErProRobot(self.cfg.robot_ip, self.cfg.local_ip)
      right: Any = None
      try:
        ec = {}
        left_info = left.robotInfo(ec)
        _check_ec(ec, "left.robotInfo")
        ec = {}
        left_q = list(left.jointPos(ec))
        _check_ec(ec, "left.jointPos")
        if len(left_q) != 7:
          raise RuntimeError(
            f"Left arm {self.cfg.robot_ip} returned {len(left_q)} joints, expected 7. "
            f"robotInfo={_format_robot_info(left_info)}"
          )

        right_local = (
          self.cfg.right_local_ip if self.cfg.right_local_ip is not None else self.cfg.local_ip
        )
        right = sdk.xMateErProRobot(self.cfg.right_robot_ip, right_local)
        ec = {}
        right_info = right.robotInfo(ec)
        _check_ec(ec, "right.robotInfo")
        ec = {}
        right_q = list(right.jointPos(ec))
        _check_ec(ec, "right.jointPos")
        if len(right_q) != 7:
          raise RuntimeError(
            f"Right arm {self.cfg.right_robot_ip} returned {len(right_q)} joints, expected 7. "
            f"robotInfo={_format_robot_info(right_info)}"
          )
      except Exception:
        handles = [h for h in (left, right) if h is not None]
        self._disconnect_handles(handles)
        raise

      self._robots = [left, right]
      self._single_14dof = False

    self._connected = True
    self._install_signal_handlers()

  def _require_connected(self) -> None:
    if not self._connected or not self._robots:
      raise RuntimeError("RokaeXCoreBackend is not connected")

  def _arm_labels(self) -> list[str]:
    return ["bimanual"] if self._single_14dof else ["left", "right"]

  def get_diagnostics(self) -> dict[str, dict[str, Any]]:
    """Read robot metadata, power/mode status, and joint state without powering motors."""
    self._require_connected()
    diagnostics: dict[str, dict[str, Any]] = {}
    for label, robot in zip(self._arm_labels(), self._robots, strict=True):
      ec: dict[str, Any] = {}
      info = robot.robotInfo(ec)
      _check_ec(ec, f"{label}.robotInfo")
      ec = {}
      power = robot.powerState(ec)
      _check_ec(ec, f"{label}.powerState")
      ec = {}
      op_mode = robot.operateMode(ec)
      _check_ec(ec, f"{label}.operateMode")
      ec = {}
      op_state = robot.operationState(ec)
      _check_ec(ec, f"{label}.operationState")
      ec = {}
      q = [float(v) for v in robot.jointPos(ec)]
      _check_ec(ec, f"{label}.jointPos")
      ec = {}
      dq = [float(v) for v in robot.jointVel(ec)]
      _check_ec(ec, f"{label}.jointVel")
      diagnostics[label] = {
        "robot_info": _format_robot_info(info),
        "power_state": str(power),
        "operate_mode": str(op_mode),
        "operation_state": str(op_state),
        "axis_count": len(q),
        "joint_pos": q,
        "joint_vel": dq,
      }
    return diagnostics

  def read_state(self) -> RobotState:
    self._require_connected()
    q_parts: list[float] = []
    dq_parts: list[float] = []
    for label, robot in zip(self._arm_labels(), self._robots, strict=True):
      ec: dict[str, Any] = {}
      q_parts.extend(float(v) for v in robot.jointPos(ec))
      _check_ec(ec, f"{label}.jointPos")
      ec = {}
      dq_parts.extend(float(v) for v in robot.jointVel(ec))
      _check_ec(ec, f"{label}.jointVel")
    return RobotState(
      q=np.asarray(q_parts, dtype=np.float64),
      dq=np.asarray(dq_parts, dtype=np.float64),
      timestamp=time.monotonic(),
    )

  def _split_joint_vector(self, q_vec: np.ndarray) -> list[list[float]]:
    if self._single_14dof:
      return [q_vec.tolist()]
    return [q_vec[:7].tolist(), q_vec[7:].tolist()]

  def _execute_rt(self, pos: np.ndarray, src_dt: float) -> None:
    sdk = self._require_sdk()
    rt_pos = _resample_linear(pos, src_dt, self.cfg.rt_dt_s)
    started_rts: list[Any] = []
    try:
      for label, robot in zip(self._arm_labels(), self._robots, strict=True):
        ec: dict[str, Any] = {}
        robot.setOperateMode(sdk.OperateMode.automatic, ec)
        _check_ec(ec, f"{label}.setOperateMode(automatic)")
        ec = {}
        # Must be set before switching to RtCommandMode.
        robot.setRtNetworkTolerance(self.cfg.rt_network_tolerance_pct, ec)
        _check_ec(ec, f"{label}.setRtNetworkTolerance")
        ec = {}
        robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, ec)
        _check_ec(ec, f"{label}.setMotionControlMode(RtCommandMode)")
        ec = {}
        robot.setPowerState(True, ec)
        _check_ec(ec, f"{label}.setPowerState(True)")

        rt = robot.getRtMotionController()
        if not rt.setFilterLimit(True, self.cfg.filter_cutoff_hz):
          raise RuntimeError(f"{label}.setFilterLimit failed")
        ec = {}
        rt.setServoJoint(
          self.cfg.rt_dt_s,
          self.cfg.servo_lookahead_s,
          self.cfg.servo_kp,
          ec,
        )
        _check_ec(ec, f"{label}.setServoJoint")
        rt.startMove(sdk.RtControllerMode.jointPosition)
        started_rts.append(rt)

      self._rt_controllers = started_rts
      t0 = time.perf_counter()
      for k in range(rt_pos.shape[0]):
        if self._abort.is_set():
          raise KeyboardInterrupt("Motion aborted by stop/signal")
        slices = self._split_joint_vector(rt_pos[k])
        for label, rt, q_slice in zip(self._arm_labels(), started_rts, slices, strict=True):
          if rt.hasMotionError():
            raise RuntimeError(f"ROKAE RT motion error detected on {label} at tick {k}")
          rt.sendCommand(sdk.JointPosition(q_slice))

        deadline = t0 + (k + 1) * self.cfg.rt_dt_s
        while True:
          remaining = deadline - time.perf_counter()
          if remaining <= 0.0:
            break
          if remaining > 0.0003:
            time.sleep(remaining - 0.0002)
    finally:
      cleanup_errors: list[Exception] = []
      for rt in started_rts:
        for fn_name in ("stopMove", "stopServoJoint"):
          try:
            getattr(rt, fn_name)()
          except Exception as exc:
            cleanup_errors.append(exc)
      self._rt_controllers = []
      if cleanup_errors and sys.exc_info()[0] is None:
        raise RuntimeError(f"RT cleanup errors: {cleanup_errors}")

  def _execute_nrt(self, pos: np.ndarray, src_dt: float) -> None:
    sdk = self._require_sdk()
    if pos.shape[0] == 1:
      indices = [0]
    else:
      stride = max(1, int(np.ceil(pos.shape[0] / 50)))
      indices = list(range(1, pos.shape[0], stride))
      if indices[-1] != pos.shape[0] - 1:
        indices.append(pos.shape[0] - 1)

    started_robots: list[tuple[str, Any]] = []
    try:
      for arm_idx, (label, robot) in enumerate(zip(self._arm_labels(), self._robots, strict=True)):
        ec: dict[str, Any] = {}
        robot.setOperateMode(sdk.OperateMode.automatic, ec)
        _check_ec(ec, f"{label}.setOperateMode(automatic)")
        ec = {}
        robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec)
        _check_ec(ec, f"{label}.setMotionControlMode(NrtCommandMode)")
        ec = {}
        robot.setPowerState(True, ec)
        _check_ec(ec, f"{label}.setPowerState(True)")
        ec = {}
        robot.moveReset(ec)
        _check_ec(ec, f"{label}.moveReset")

        cmds = []
        for idx in indices:
          q_slice = self._split_joint_vector(pos[idx])[arm_idx]
          zone = 0.0 if idx == indices[-1] else self.cfg.nrt_zone_mm
          cmd = sdk.MoveAbsJCommand(q_slice, -1.0, zone)
          cmd.jointSpeed = self.cfg.nrt_joint_speed_frac
          cmds.append(cmd)
        ec = {}
        robot.moveAppend(cmds, sdk.PyString(), ec)
        _check_ec(ec, f"{label}.moveAppend")
        ec = {}
        robot.moveStart(ec)
        _check_ec(ec, f"{label}.moveStart")
        started_robots.append((label, robot))

      timeout_s = max(10.0, (pos.shape[0] - 1) * src_dt * 4.0 + 10.0)
      t0 = time.monotonic()
      while True:
        if self._abort.is_set():
          raise KeyboardInterrupt("Motion aborted by stop/signal")
        all_idle = True
        for label, robot in started_robots:
          ec = {}
          pwr = robot.powerState(ec)
          _check_ec(ec, f"{label}.powerState")
          if pwr != sdk.PowerState.on:
            raise RuntimeError(f"ROKAE {label} left PowerState.on during NRT move: {pwr}")
          ec = {}
          state = robot.operationState(ec)
          _check_ec(ec, f"{label}.operationState")
          if state != sdk.OperationState.idle:
            all_idle = False
        if all_idle:
          break
        if time.monotonic() - t0 > timeout_s:
          raise TimeoutError(f"ROKAE NRT move timed out after {timeout_s:.1f} s")
        time.sleep(0.02)
    finally:
      for label, robot in started_robots:
        try:
          ec = {}
          robot.stop(ec)
        except Exception:
          pass

  def execute_trajectory(self, traj: PlannedTrajectory) -> None:
    self._require_connected()
    if self.cfg.read_only:
      raise RuntimeError("RokaeXCoreBackend is configured with read_only=True")
    if not traj.success:
      raise ValueError(f"Cannot execute unsuccessful trajectory: status={traj.status!r}")
    pos = np.asarray(traj.positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != NUM_JOINTS or pos.shape[0] == 0:
      raise ValueError(f"Expected trajectory shape (T, {NUM_JOINTS}), got {pos.shape}")
    if not np.all(np.isfinite(pos)):
      raise ValueError("Trajectory positions contain non-finite values")
    if not np.isfinite(traj.dt) or traj.dt <= 0.0:
      raise ValueError(f"Trajectory dt must be finite and > 0, got {traj.dt}")

    self._abort.clear()
    if self.cfg.control_mode == "rt":
      self._execute_rt(pos, traj.dt)
    else:
      self._execute_nrt(pos, traj.dt)

  def stop(self) -> None:
    self._abort.set()
    if self.cfg.read_only:
      return
    errors: list[Exception] = []
    for rt in list(self._rt_controllers):
      for fn_name in ("stopMove", "stopServoJoint"):
        try:
          getattr(rt, fn_name)()
        except Exception as exc:
          errors.append(exc)
    for robot in self._robots:
      try:
        ec: dict[str, Any] = {}
        robot.stop(ec)
      except Exception as exc:
        errors.append(exc)
    if errors:
      raise RuntimeError(f"Errors while stopping ROKAE robot: {errors}")

  def close(self) -> None:
    try:
      if self._connected and not self.cfg.read_only:
        try:
          self.stop()
        except Exception:
          pass
      self._disconnect_handles(self._robots)
    finally:
      self._robots = []
      self._rt_controllers = []
      self._connected = False
      self._restore_signal_handlers()

  def __enter__(self) -> RokaeXCoreBackend:
    self.connect()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.close()
