"""Fail-fast trajectory validation and smooth velocity-limited retiming."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import PchipInterpolator

from .. import ALL_JOINT_NAMES, bimanual_urdf_path
from .types import NUM_JOINTS, PlannedTrajectory, SafetyConfig

# AR5-P-ZY wrist J6/J7 octagonal coupling envelopes in (J6_deg, J7_deg) CCW order
# from the official hardware installation manual (DOC-00002212, Figs. 4-4 & 4-5).
_WRIST_COUPLED_VERTICES_DEG: dict[str, tuple[tuple[float, float], ...]] = {
  "left": (
    (-60.0, -49.0),
    (-17.0, -90.0),
    (23.0, -90.0),
    (60.0, -49.0),
    (60.0, 49.0),
    (23.0, 90.0),
    (-23.0, 90.0),
    (-60.0, 49.0),
  ),
  "right": (
    (-60.0, -49.0),
    (-23.0, -90.0),
    (23.0, -90.0),
    (60.0, -49.0),
    (60.0, 49.0),
    (23.0, 90.0),
    (-17.0, 90.0),
    (-60.0, 49.0),
  ),
}


def _build_inward_halfspaces(
  vertices_deg: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, np.ndarray]:
  pts = np.radians(np.asarray(vertices_deg, dtype=np.float64))
  normals: list[np.ndarray] = []
  offsets: list[float] = []
  n = pts.shape[0]
  for i in range(n):
    p0 = pts[i]
    p1 = pts[(i + 1) % n]
    edge = p1 - p0
    # CCW polygon -> inward unit normal is (-dy, dx) / ||edge||.
    normal = np.array([-edge[1], edge[0]], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    normals.append(normal)
    offsets.append(float(np.dot(normal, p0)))
  return np.vstack(normals), np.asarray(offsets, dtype=np.float64)


_WRIST_COUPLED_HALFSPACES: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {
  side: (
    *_build_inward_halfspaces(verts),
    ALL_JOINT_NAMES.index(f"{side}_joint_6"),
    ALL_JOINT_NAMES.index(f"{side}_joint_7"),
  )
  for side, verts in _WRIST_COUPLED_VERTICES_DEG.items()
}


def _parse_urdf_joint_limits(urdf_path: Path) -> tuple[np.ndarray, np.ndarray]:
  root = ET.parse(urdf_path).getroot()
  limits: dict[str, tuple[float, float]] = {}
  for joint in root.findall("joint"):
    name = joint.attrib.get("name")
    if name not in ALL_JOINT_NAMES:
      continue
    lim = joint.find("limit")
    if lim is None or "lower" not in lim.attrib or "upper" not in lim.attrib:
      raise ValueError(f"Joint {name!r} in {urdf_path} is missing lower/upper limit attributes")
    lower = float(lim.attrib["lower"])
    upper = float(lim.attrib["upper"])
    if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
      raise ValueError(f"Invalid limits [{lower}, {upper}] for joint {name!r} in {urdf_path}")
    limits[name] = (lower, upper)
  missing = [name for name in ALL_JOINT_NAMES if name not in limits]
  if missing:
    raise ValueError(f"Missing joint limits in {urdf_path}: {missing}")
  lowers = np.array([limits[name][0] for name in ALL_JOINT_NAMES], dtype=np.float64)
  uppers = np.array([limits[name][1] for name in ALL_JOINT_NAMES], dtype=np.float64)
  return lowers, uppers


def _quintic_time_warp(tau: np.ndarray) -> np.ndarray:
  """Minimum-jerk map [0, 1] -> [0, 1] with zero endpoint velocity and acceleration."""
  return tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))


class TrajectorySafetyGuard:
  """Validates trajectories against URDF limits and enforces smooth speed bounds."""

  def __init__(self, urdf_path: Path | None = None) -> None:
    self.urdf_path: Path = Path(urdf_path) if urdf_path is not None else bimanual_urdf_path()
    self.lower, self.upper = _parse_urdf_joint_limits(self.urdf_path)

  def _check_joint_limits(self, positions: np.ndarray, margin: float) -> None:
    lo = self.lower + margin
    hi = self.upper - margin
    if np.any(lo >= hi):
      bad = [ALL_JOINT_NAMES[i] for i in range(NUM_JOINTS) if lo[i] >= hi[i]]
      raise ValueError(f"joint_margin_rad={margin} leaves empty range for joints: {bad}")
    below = np.where(np.any(positions < lo, axis=0))[0]
    above = np.where(np.any(positions > hi, axis=0))[0]
    if below.size or above.size:
      details: list[str] = []
      for i in below:
        details.append(
          f"{ALL_JOINT_NAMES[i]} min={positions[:, i].min():.5f} < {lo[i]:.5f}"
        )
      for i in above:
        details.append(
          f"{ALL_JOINT_NAMES[i]} max={positions[:, i].max():.5f} > {hi[i]:.5f}"
        )
      raise ValueError("Trajectory violates joint limits: " + "; ".join(details))
    wrist_details: list[str] = []
    for side, (normals, offsets, idx6, idx7) in _WRIST_COUPLED_HALFSPACES.items():
      pts = np.column_stack((positions[:, idx6], positions[:, idx7]))
      # Signed inward distance to each edge: >= margin is valid inside the octagon.
      signed_dist = pts @ normals.T - offsets[None, :]
      min_dist_per_step = signed_dist.min(axis=1)
      worst_step = int(np.argmin(min_dist_per_step))
      worst_dist = float(min_dist_per_step[worst_step])
      if worst_dist < margin:
        j6_deg = float(np.degrees(positions[worst_step, idx6]))
        j7_deg = float(np.degrees(positions[worst_step, idx7]))
        wrist_details.append(
          f"{side} wrist J6={j6_deg:.2f} deg, J7={j7_deg:.2f} deg at step {worst_step} "
          f"(margin={worst_dist:.5f} rad < {margin:.5f} rad)"
        )
    if wrist_details:
      raise ValueError(
        "Trajectory violates AR5-P-ZY wrist J6/J7 coupling envelope: "
        + "; ".join(wrist_details)
      )

  def validate_and_retime(
    self,
    traj: PlannedTrajectory,
    current_q: np.ndarray,
    cfg: SafetyConfig,
  ) -> PlannedTrajectory:
    """Validate trajectory safety and smoothly retime if speed/step limits are exceeded."""
    q0 = np.asarray(current_q, dtype=np.float64)
    if q0.shape != (NUM_JOINTS,) or not np.all(np.isfinite(q0)):
      raise ValueError(f"current_q must be finite with shape ({NUM_JOINTS},), got {q0.shape}")
    if not traj.success:
      raise ValueError(f"Cannot execute unsuccessful trajectory: status={traj.status!r}")
    if not np.isfinite(traj.dt) or traj.dt <= 0.0:
      raise ValueError(f"Trajectory dt must be finite and > 0, got {traj.dt}")

    pos = np.asarray(traj.positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != NUM_JOINTS or pos.shape[0] == 0:
      raise ValueError(
        f"Trajectory positions must have shape (T, {NUM_JOINTS}) with T >= 1, got {pos.shape}"
      )
    if not np.all(np.isfinite(pos)):
      raise ValueError("Trajectory positions contain non-finite values")
    if traj.velocities is not None:
      vel_in = np.asarray(traj.velocities, dtype=np.float64)
      if vel_in.shape != pos.shape or not np.all(np.isfinite(vel_in)):
        raise ValueError(
          f"Trajectory velocities must be finite with shape {pos.shape}, got {vel_in.shape}"
        )
    else:
      vel_in = None

    self._check_joint_limits(pos, cfg.joint_margin_rad)

    start_jump = float(np.max(np.abs(pos[0] - q0)))
    if start_jump > cfg.start_continuity_tol_rad:
      raise ValueError(
        f"Trajectory start jump {start_jump:.5f} rad exceeds "
        f"start_continuity_tol_rad={cfg.start_continuity_tol_rad:.5f} rad"
      )

    if pos.shape[0] == 1:
      return PlannedTrajectory(
        positions=pos.copy(),
        velocities=np.zeros_like(pos),
        dt=traj.dt,
        success=True,
        status=traj.status,
        solve_time_s=traj.solve_time_s,
      )

    diffs = np.diff(pos, axis=0)
    peak_step = float(np.max(np.abs(diffs)))
    peak_vel = peak_step / traj.dt
    vel_in_peak = float(np.max(np.abs(vel_in))) if vel_in is not None else 0.0

    needs_retime = (
      peak_vel > cfg.max_joint_vel_rad_s
      or peak_step > cfg.max_step_rad
      or vel_in_peak > cfg.max_joint_vel_rad_s
    )
    if not needs_retime:
      vel_out = vel_in.copy() if vel_in is not None else np.gradient(pos, traj.dt, axis=0)
      return PlannedTrajectory(
        positions=pos.copy(),
        velocities=vel_out,
        dt=traj.dt,
        success=True,
        status=traj.status,
        solve_time_s=traj.solve_time_s,
      )

    # Deduplicate consecutive identical knots so PCHIP arc-length parameter is strictly increasing.
    seg_len = np.max(np.abs(diffs), axis=1)
    keep_mask = np.concatenate(([True], seg_len > 1e-12))
    unique_pos = pos[keep_mask]
    if unique_pos.shape[0] == 1:
      return PlannedTrajectory(
        positions=pos.copy(),
        velocities=np.zeros_like(pos),
        dt=traj.dt,
        success=True,
        status=traj.status,
        solve_time_s=traj.solve_time_s,
      )

    arc = np.concatenate(([0.0], np.cumsum(np.max(np.abs(np.diff(unique_pos, axis=0)), axis=1))))
    total_arc = float(arc[-1])
    s_knots = arc / total_arc
    interp = PchipInterpolator(s_knots, unique_pos, axis=0)

    # Peak derivative of the quintic time warp is 15/8 = 1.875.
    # For L_inf arc-length parameterization, |dq/ds|_inf <= total_arc (slightly larger if cubic slopes rise).
    eff_vel_limit = min(cfg.max_joint_vel_rad_s, cfg.max_step_rad / traj.dt)
    duration = max((pos.shape[0] - 1) * traj.dt, 1.875 * total_arc / eff_vel_limit * 1.05)

    for _ in range(16):
      n_steps = max(pos.shape[0], int(np.ceil(duration / traj.dt)) + 1)
      tau = np.linspace(0.0, 1.0, n_steps)
      s_samples = _quintic_time_warp(tau)
      q_new = interp(s_samples)
      q_new[0] = pos[0]
      q_new[-1] = pos[-1]

      new_step = float(np.max(np.abs(np.diff(q_new, axis=0))))
      new_vel = new_step / traj.dt
      if new_vel <= cfg.max_joint_vel_rad_s and new_step <= cfg.max_step_rad:
        self._check_joint_limits(q_new, cfg.joint_margin_rad)
        vel_new = np.gradient(q_new, traj.dt, axis=0)
        vel_new[0] = 0.0
        vel_new[-1] = 0.0
        return PlannedTrajectory(
          positions=q_new,
          velocities=vel_new,
          dt=traj.dt,
          success=True,
          status=f"{traj.status}_retimed",
          solve_time_s=traj.solve_time_s,
        )

      ratio = max(new_vel / cfg.max_joint_vel_rad_s, new_step / cfg.max_step_rad)
      duration *= max(1.05, ratio * 1.03)

    raise ValueError(
      f"Failed to retime trajectory within max_joint_vel_rad_s={cfg.max_joint_vel_rad_s} "
      f"and max_step_rad={cfg.max_step_rad}"
    )
