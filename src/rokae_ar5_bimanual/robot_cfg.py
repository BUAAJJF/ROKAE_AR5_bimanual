"""ROKAE AR5 bimanual entity configuration for mjlab."""

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from . import ALL_JOINT_NAMES, bimanual_mjcf_path


def _load_home_joint_pos() -> dict[str, float]:
  """Read the 'home' keyframe joint positions directly from the MJCF asset."""
  model = mujoco.MjSpec.from_file(str(bimanual_mjcf_path())).compile()
  key = model.key("home")
  return {
    name: float(key.qpos[model.jnt_qposadr[model.joint(name).id]])
    for name in ALL_JOINT_NAMES
  }


HOME_JOINT_POS: dict[str, float] = _load_home_joint_pos()


def get_rokae_ar5_bimanual_spec() -> mujoco.MjSpec:
  """Load the bimanual MJCF spec configured for multi-entity mjlab scenes."""
  spec = mujoco.MjSpec.from_file(str(bimanual_mjcf_path()))
  spec.option.timestep = 0.002
  for key in list(spec.keys):
    spec.delete(key)
  return spec


INIT_STATE = EntityCfg.InitialStateCfg(
  joint_pos=dict(HOME_JOINT_POS),
  joint_vel={".*": 0.0},
)

ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(
      target_names_expr=("left_joint_[1-7]", "right_joint_[1-7]"),
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_rokae_ar5_bimanual_cfg() -> EntityCfg:
  """Return the mjlab EntityCfg for the 14-DOF ROKAE AR5 bimanual robot."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_rokae_ar5_bimanual_spec,
    articulation=ARTICULATION,
  )
