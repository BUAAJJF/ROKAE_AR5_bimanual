"""Public control package exports with lazy GPU planner import."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .backends import (
  DualArmBackend,
  MujocoBimanualBackend,
  RokaeConnectionCfg,
  RokaeXCoreBackend,
  load_xcoresdk_python,
)
from .runner import BimanualController
from .safety import TrajectorySafetyGuard
from .scene import ObstacleBox, ObstacleSphere, default_tabletop_obstacles, to_curobo_scene
from .types import (
  BimanualTarget,
  IKSolution,
  PlannedTrajectory,
  RobotState,
  SafetyConfig,
  TargetPose,
)

if TYPE_CHECKING:
  from .planner import CuRoboBimanualPlanner


def __getattr__(name: str) -> Any:
  if name == "CuRoboBimanualPlanner":
    from .planner import CuRoboBimanualPlanner

    return CuRoboBimanualPlanner
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
  "TargetPose",
  "BimanualTarget",
  "RobotState",
  "IKSolution",
  "PlannedTrajectory",
  "SafetyConfig",
  "ObstacleBox",
  "ObstacleSphere",
  "default_tabletop_obstacles",
  "to_curobo_scene",
  "TrajectorySafetyGuard",
  "DualArmBackend",
  "MujocoBimanualBackend",
  "RokaeConnectionCfg",
  "RokaeXCoreBackend",
  "load_xcoresdk_python",
  "BimanualController",
  "CuRoboBimanualPlanner",
]
