"""ROKAE AR5 bimanual robot asset paths and joint name constants."""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
ASSETS_DIR: Path = REPO_ROOT / "assets"

LEFT_JOINT_NAMES: tuple[str, ...] = tuple(f"left_joint_{i}" for i in range(1, 8))
RIGHT_JOINT_NAMES: tuple[str, ...] = tuple(f"right_joint_{i}" for i in range(1, 8))
ALL_JOINT_NAMES: tuple[str, ...] = LEFT_JOINT_NAMES + RIGHT_JOINT_NAMES


def bimanual_mjcf_path() -> Path:
  """Return the path to the standalone bimanual MJCF model."""
  return ASSETS_DIR / "mjcf" / "rokae_ar5_bimanual.xml"


def left_mjcf_path() -> Path:
  """Return the path to the left-arm standalone MJCF model."""
  return ASSETS_DIR / "mjcf" / "rokae_ar5_left.xml"


def right_mjcf_path() -> Path:
  """Return the path to the right-arm standalone MJCF model."""
  return ASSETS_DIR / "mjcf" / "rokae_ar5_right.xml"


def scene_mjcf_path() -> Path:
  """Return the path to the bimanual tabletop scene MJCF."""
  return ASSETS_DIR / "mjcf" / "scene_bimanual.xml"


def bimanual_urdf_path() -> Path:
  """Return the path to the compiled bimanual URDF."""
  return ASSETS_DIR / "urdf" / "rokae_ar5_bimanual.urdf"


def curobo_config_path() -> Path:
  """Return the path to the bimanual cuRobo robot configuration YAML."""
  return REPO_ROOT / "config" / "curobo" / "rokae_ar5_bimanual.yml"


__all__ = [
  "REPO_ROOT",
  "ASSETS_DIR",
  "LEFT_JOINT_NAMES",
  "RIGHT_JOINT_NAMES",
  "ALL_JOINT_NAMES",
  "bimanual_mjcf_path",
  "left_mjcf_path",
  "right_mjcf_path",
  "scene_mjcf_path",
  "bimanual_urdf_path",
  "curobo_config_path",
]
