"""Tabletop and primitive obstacle scene definitions shared by planner and MuJoCo."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import yaml

from .. import REPO_ROOT
from .types import _normalize_quaternion_wxyz, _validate_vec3


@dataclass(frozen=True)
class ObstacleBox:
  """Axis-aligned or oriented box obstacle with FULL edge lengths [Lx, Ly, Lz]."""

  name: str
  center_xyz: tuple[float, float, float]
  size_xyz: tuple[float, float, float]
  quaternion_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("ObstacleBox.name must be non-empty")
    object.__setattr__(self, "center_xyz", _validate_vec3(self.center_xyz, "center_xyz"))
    size = _validate_vec3(self.size_xyz, "size_xyz")
    if any(dim <= 0.0 for dim in size):
      raise ValueError(f"ObstacleBox.size_xyz must be strictly positive, got {size}")
    object.__setattr__(self, "size_xyz", size)
    object.__setattr__(
      self,
      "quaternion_wxyz",
      _normalize_quaternion_wxyz(self.quaternion_wxyz, "quaternion_wxyz"),
    )


@dataclass(frozen=True)
class ObstacleSphere:
  """Spherical obstacle in world frame."""

  name: str
  center_xyz: tuple[float, float, float]
  radius: float

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("ObstacleSphere.name must be non-empty")
    object.__setattr__(self, "center_xyz", _validate_vec3(self.center_xyz, "center_xyz"))
    r = float(self.radius)
    if not np.isfinite(r) or r <= 0.0:
      raise ValueError(f"ObstacleSphere.radius must be finite and > 0, got {self.radius}")
    object.__setattr__(self, "radius", r)


def default_tabletop_obstacles() -> list[ObstacleBox]:
  """Load exact floor and front table boxes from config/stand_params.yaml."""
  params_path = REPO_ROOT / "config" / "stand_params.yaml"
  with params_path.open("r", encoding="utf-8") as fh:
    params = yaml.safe_load(fh)
  scene = params["scene"]
  table_center_x = float(scene["table_center_x"])
  table_center_y = float(scene["table_center_y"])
  table_top_z = float(scene["table_top_z"])
  table_size_x = float(scene["table_size_x"])
  table_size_y = float(scene["table_size_y"])
  table_thickness = float(scene["table_thickness"])
  return [
    ObstacleBox(
      name="floor",
      center_xyz=(0.0, 0.0, -0.05),
      size_xyz=(4.0, 4.0, 0.10),
    ),
    ObstacleBox(
      name="front_table",
      center_xyz=(table_center_x, table_center_y, table_top_z - table_thickness / 2.0),
      size_xyz=(table_size_x, table_size_y, table_thickness),
    ),
  ]


def to_curobo_scene(
  boxes: Sequence[ObstacleBox],
  spheres: Sequence[ObstacleSphere] = (),
):
  """Convert obstacle primitives to a curobo.scene.Scene instance."""
  from curobo.scene import Cuboid, Scene, Sphere

  cuboids = [
    Cuboid(
      name=box.name,
      dims=list(box.size_xyz),
      pose=[*box.center_xyz, *box.quaternion_wxyz],
    )
    for box in boxes
  ]
  sphere_objs = [
    Sphere(
      name=sph.name,
      radius=sph.radius,
      pose=[*sph.center_xyz, 1.0, 0.0, 0.0, 0.0],
    )
    for sph in spheres
  ]
  return Scene(cuboid=cuboids, sphere=sphere_objs)
