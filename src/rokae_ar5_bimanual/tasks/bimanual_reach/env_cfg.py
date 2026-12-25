"""Environment configuration for the 14-DOF ROKAE AR5 bimanual reach task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from ...robot_cfg import get_rokae_ar5_bimanual_cfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

LEFT_TARGET_POS: tuple[float, float, float] = (0.45, 0.20, 1.00)
RIGHT_TARGET_POS: tuple[float, float, float] = (0.45, -0.20, 1.00)

_TARGET_CACHE: dict[tuple[tuple[float, float, float], torch.device], torch.Tensor] = {}


def tcp_reach_reward(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, float, float],
  std: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Gaussian kernel over TCP-to-target distance in each env's local frame."""
  robot: Entity = env.scene[asset_cfg.name]
  site_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  key = (target_pos, site_pos_w.device)
  offset = _TARGET_CACHE.get(key)
  if offset is None:
    offset = torch.tensor(target_pos, dtype=site_pos_w.dtype, device=key[1])
    _TARGET_CACHE[key] = offset
  target_w = env.scene.env_origins + offset
  err_sq = torch.sum(torch.square(target_w - site_pos_w), dim=-1)
  return torch.exp(-err_sq / (std * std))


def rokae_ar5_bimanual_reach_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build the 14-DOF ROKAE AR5 bimanual reach environment config."""
  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.0, n_max=1.0),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  critic_terms = {**actor_terms}

  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=("left_joint_[1-7]", "right_joint_[1-7]"),
      scale=0.35,
      use_default_offset=True,
    )
  }

  events = {
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("left_joint_[1-7]", "right_joint_[1-7]"),
        ),
      },
    ),
  }

  rewards = {
    "left_reach": RewardTermCfg(
      func=tcp_reach_reward,
      weight=1.0,
      params={
        "target_pos": LEFT_TARGET_POS,
        "std": 0.2,
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_tcp",)),
      },
    ),
    "right_reach": RewardTermCfg(
      func=tcp_reach_reward,
      weight=1.0,
      params={
        "target_pos": RIGHT_TARGET_POS,
        "std": 0.2,
        "asset_cfg": SceneEntityCfg("robot", site_names=("right_tcp",)),
      },
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-5.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("left_joint_[1-7]", "right_joint_[1-7]"),
        ),
      },
    ),
    "joint_vel_l2": RewardTermCfg(
      func=mdp.joint_vel_l2,
      weight=-0.001,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("left_joint_[1-7]", "right_joint_[1-7]"),
        ),
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "nan_detection": TerminationTermCfg(func=mdp.nan_detection),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=1,
      env_spacing=2.0,
      entities={"robot": get_rokae_ar5_bimanual_cfg()},
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.WORLD,
      lookat=(0.25, 0.0, 1.05),
      distance=1.8,
      elevation=-20.0,
      azimuth=135.0,
      fovy=50.0,
    ),
    sim=SimulationCfg(
      nconmax=64,
      njmax=256,
      mujoco=MujocoCfg(
        timestep=0.002,
        iterations=10,
        ls_iterations=20,
        impratio=10,
      ),
    ),
    decimation=10,
    episode_length_s=6.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False

  return cfg
