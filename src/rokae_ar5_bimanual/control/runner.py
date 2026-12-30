"""High-level controller tying planner, safety guard, and dual-arm backend together."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .. import ALL_JOINT_NAMES, bimanual_mjcf_path
from .backends import DualArmBackend
from .safety import TrajectorySafetyGuard
from .types import BimanualTarget, PlannedTrajectory, SafetyConfig


def _load_home_q() -> np.ndarray:
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  key = model.key("home")
  return np.array(
    [key.qpos[model.jnt_qposadr[model.joint(name).id]] for name in ALL_JOINT_NAMES],
    dtype=np.float64,
  )


class BimanualController:
  """Plans collision-free trajectories, enforces safety retiming, and executes them."""

  def __init__(
    self,
    planner: Any,
    backend: DualArmBackend,
    safety_cfg: SafetyConfig | None = None,
    safety_guard: TrajectorySafetyGuard | None = None,
  ) -> None:
    self.planner = planner
    self.backend = backend
    self.safety_cfg = safety_cfg if safety_cfg is not None else SafetyConfig()
    self.safety_guard = safety_guard if safety_guard is not None else TrajectorySafetyGuard()

  def move_to_poses(self, target: BimanualTarget, **plan_kwargs: Any) -> PlannedTrajectory:
    """Read live state, plan to bimanual TCP poses, safety-retime, and execute."""
    state = self.backend.read_state()
    raw = self.planner.plan_to_poses(state.q, target, **plan_kwargs)
    safe = self.safety_guard.validate_and_retime(raw, state.q, self.safety_cfg)
    self.backend.execute_trajectory(safe)
    return safe

  def move_to_joints(self, target_q: np.ndarray, **plan_kwargs: Any) -> PlannedTrajectory:
    """Read live state, plan to a 14-DOF joint goal, safety-retime, and execute."""
    state = self.backend.read_state()
    q_goal = np.asarray(target_q, dtype=np.float64)
    raw = self.planner.plan_to_joints(state.q, q_goal, **plan_kwargs)
    safe = self.safety_guard.validate_and_retime(raw, state.q, self.safety_cfg)
    self.backend.execute_trajectory(safe)
    return safe

  def move_to_home(self, **plan_kwargs: Any) -> PlannedTrajectory:
    """Plan and execute a motion to the repository MJCF home keyframe."""
    return self.move_to_joints(_load_home_q(), **plan_kwargs)
