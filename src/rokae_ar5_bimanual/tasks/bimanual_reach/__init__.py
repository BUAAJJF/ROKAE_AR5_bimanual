"""ROKAE AR5 bimanual reach task registration."""

from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import rokae_ar5_bimanual_reach_env_cfg
from .rl_cfg import rokae_ar5_bimanual_reach_ppo_runner_cfg

register_mjlab_task(
  task_id="RokaeAR5-BimanualReach",
  env_cfg=rokae_ar5_bimanual_reach_env_cfg(),
  play_env_cfg=rokae_ar5_bimanual_reach_env_cfg(play=True),
  rl_cfg=rokae_ar5_bimanual_reach_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)
