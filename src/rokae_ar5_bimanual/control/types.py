"""Shared data types for bimanual planning, safety, and robot control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import ALL_JOINT_NAMES

NUM_JOINTS: int = len(ALL_JOINT_NAMES)


def _normalize_quaternion_wxyz(
  q: tuple[float, float, float, float], name: str = "quaternion_wxyz"
) -> tuple[float, float, float, float]:
  arr = np.asarray(q, dtype=np.float64)
  if arr.shape != (4,):
    raise ValueError(f"{name} must have length 4, got shape {arr.shape}")
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"{name} must contain only finite values, got {arr}")
  norm = float(np.linalg.norm(arr))
  if norm <= 1e-6:
    raise ValueError(f"{name} norm must be > 1e-6, got {norm}")
  unit = arr / norm
  return (float(unit[0]), float(unit[1]), float(unit[2]), float(unit[3]))


def _validate_vec3(
  v: tuple[float, float, float], name: str = "position"
) -> tuple[float, float, float]:
  arr = np.asarray(v, dtype=np.float64)
  if arr.shape != (3,):
    raise ValueError(f"{name} must have length 3, got shape {arr.shape}")
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"{name} must contain only finite values, got {arr}")
  return (float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass(frozen=True)
class TargetPose:
  """Cartesian pose in world frame using wxyz unit quaternion convention."""

  position: tuple[float, float, float]
  quaternion_wxyz: tuple[float, float, float, float]

  def __post_init__(self) -> None:
    object.__setattr__(self, "position", _validate_vec3(self.position, "position"))
    object.__setattr__(
      self,
      "quaternion_wxyz",
      _normalize_quaternion_wxyz(self.quaternion_wxyz, "quaternion_wxyz"),
    )


@dataclass(frozen=True)
class BimanualTarget:
  """Simultaneous world-frame TCP targets for left and right arms."""

  left: TargetPose
  right: TargetPose


@dataclass
class RobotState:
  """Measured 14-DOF robot state ordered by ALL_JOINT_NAMES."""

  q: np.ndarray
  dq: np.ndarray
  timestamp: float

  def __post_init__(self) -> None:
    self.q = np.asarray(self.q, dtype=np.float64)
    self.dq = np.asarray(self.dq, dtype=np.float64)
    self.timestamp = float(self.timestamp)
    if self.q.shape != (NUM_JOINTS,):
      raise ValueError(f"RobotState.q must have shape ({NUM_JOINTS},), got {self.q.shape}")
    if self.dq.shape != (NUM_JOINTS,):
      raise ValueError(f"RobotState.dq must have shape ({NUM_JOINTS},), got {self.dq.shape}")
    if not (np.all(np.isfinite(self.q)) and np.all(np.isfinite(self.dq))):
      raise ValueError("RobotState.q and RobotState.dq must contain only finite values")
    if not np.isfinite(self.timestamp):
      raise ValueError(f"RobotState.timestamp must be finite, got {self.timestamp}")


@dataclass
class IKSolution:
  """Result of a bimanual inverse kinematics solve."""

  success: bool
  q: np.ndarray
  left_pos_err_m: float
  right_pos_err_m: float
  left_rot_err_rad: float
  right_rot_err_rad: float
  solve_time_s: float

  def __post_init__(self) -> None:
    self.q = np.asarray(self.q, dtype=np.float64)
    if self.q.shape != (NUM_JOINTS,):
      raise ValueError(f"IKSolution.q must have shape ({NUM_JOINTS},), got {self.q.shape}")


@dataclass
class PlannedTrajectory:
  """Time-sampled 14-DOF joint trajectory ordered by ALL_JOINT_NAMES."""

  positions: np.ndarray
  velocities: np.ndarray | None
  dt: float
  success: bool
  status: str
  solve_time_s: float

  def __post_init__(self) -> None:
    self.positions = np.asarray(self.positions, dtype=np.float64)
    if self.velocities is not None:
      self.velocities = np.asarray(self.velocities, dtype=np.float64)
    self.dt = float(self.dt)
    self.solve_time_s = float(self.solve_time_s)


@dataclass(frozen=True)
class SafetyConfig:
  """Joint-space velocity, step, start-continuity, and limit-margin guards."""

  max_joint_vel_rad_s: float = 0.50
  max_step_rad: float = 0.05
  start_continuity_tol_rad: float = 0.05
  joint_margin_rad: float = 0.01

  def __post_init__(self) -> None:
    if not np.isfinite(self.max_joint_vel_rad_s) or self.max_joint_vel_rad_s <= 0.0:
      raise ValueError(
        f"max_joint_vel_rad_s must be finite and > 0, got {self.max_joint_vel_rad_s}"
      )
    if not np.isfinite(self.max_step_rad) or self.max_step_rad <= 0.0:
      raise ValueError(f"max_step_rad must be finite and > 0, got {self.max_step_rad}")
    if (
      not np.isfinite(self.start_continuity_tol_rad)
      or self.start_continuity_tol_rad < 0.0
    ):
      raise ValueError(
        "start_continuity_tol_rad must be finite and >= 0, "
        f"got {self.start_continuity_tol_rad}"
      )
    if not np.isfinite(self.joint_margin_rad) or self.joint_margin_rad < 0.0:
      raise ValueError(f"joint_margin_rad must be finite and >= 0, got {self.joint_margin_rad}")
