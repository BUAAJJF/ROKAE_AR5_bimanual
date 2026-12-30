# ROKAE AR5 Bimanual

Unified asset pipeline, `mjlab` RL task (`RokaeAR5-BimanualReach`), and ROS 2 Humble description / MoveIt 2 packages for the dual-arm ROKAE AR5 (`AR5-5_08L-W4C4A6-ZY2` + `AR5-5_08R-W4C4A6-ZY2`) platform mounted on the official Siemens NX CAD mobile stand.

## Stand CAD Dimensions (Official STEP)

Source CAD: `assets/cad/rokae_ar5_stand.stp` (exported to meter-scale STLs in `assets/meshes/stand/` by `scripts/import_stand_step.py`, 50 tiny fasteners omitted):

- Total stand height: `1.4073 m`
- Dual-arm shoulder axis height: `1.3323 m`
- Left / Right arm counterbore mounting faces: `[0.0, ±0.015, 1.332263] m` (30 mm span; `t_pose` TCP at `[0.0, ±0.8895, 1.3323] m`)
- X-base footprint: `873.8 × 873.8 mm`, plate height `92.0–112.0 mm`

## Directory Layout

- `config/stand_params.yaml`: Single source of truth for CAD stand collision/inertia parameters, arm mount transforms, sensor/TCP mounts, table dimensions, and keyframes.
- `assets/cad/rokae_ar5_stand.stp`: Official Siemens NX STEP CAD assembly for the mobile stand.
- `scripts/import_stand_step.py`: Converts `rokae_ar5_stand.stp` into 4 Robot-frame STLs (`stand_casters.stl`, `stand_xbase.stl`, `stand_column.stl`, `stand_t_mount.stl`).
- `scripts/build_assets.py`: Regenerates MJCF models, URDFs, and ROS 2 assets from `config/stand_params.yaml`.
- `scripts/preview_render.py`: Offscreen renderer producing preview PNGs in `assets/previews/`.
- `assets/meshes/`: Upstream arm STLs (`AR5-5_08L-W4C4A6-ZY2`, `AR5-5_08R-W4C4A6-ZY2`) and generated stand STLs.
- `assets/mjcf/`: `rokae_ar5_bimanual.xml`, `rokae_ar5_left.xml`, `rokae_ar5_right.xml`, `assets.xml`, `scene_bimanual.xml`.
- `assets/urdf/`: Compiled URDFs and upstream reference xacro/SRDF files.
- `src/rokae_ar5_bimanual/`: Python package exposing asset paths, `robot_cfg.py`, `tasks/bimanual_reach/`, `train.py`, and `play.py`.
- `ros2/rokae_ar5_bimanual_description/`: URDF/xacro, RViz config, and `display.launch.py`.
- `ros2/rokae_ar5_bimanual_moveit_config/`: SRDF, controllers, kinematics, limits, and `demo.launch.py`.
- `tests/test_assets.py`: Asset invariants, FK parity, IK, and ROS 2 config audit suite.

## Install

```bash
pip install -e .
# With optional extras:
pip install -e ".[rl,ik,dev]"
```

## Regenerate Assets

Edit `config/stand_params.yaml`, then run:

```bash
python scripts/build_assets.py
```

## MuJoCo Preview

```bash
python -m mujoco.viewer --mjcf assets/mjcf/scene_bimanual.xml
```

## mjlab Training and Play

```bash
rokae-ar5-train RokaeAR5-BimanualReach --env.scene.num-envs 1024
rokae-ar5-play RokaeAR5-BimanualReach
```

`RokaeAR5-BimanualReach` uses a 14-DOF `JointPositionActionCfg` (`use_default_offset=True`, `scale=0.35`, `decimation=10`, `timestep=0.002`) tracking local tabletop targets `[0.45, +0.20, 1.00]` (`left_tcp`) and `[0.45, -0.20, 1.00]` (`right_tcp`). Training logs locally to TensorBoard (`logger="tensorboard"`, `upload_model=False`).

## ROS 2 Humble Build and Launch

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/rokae_ws/src
ln -s /home/yhh/rokae_ar5_bimanual/ros2/rokae_ar5_bimanual_description ~/rokae_ws/src/
ln -s /home/yhh/rokae_ar5_bimanual/ros2/rokae_ar5_bimanual_moveit_config ~/rokae_ws/src/
cd ~/rokae_ws && colcon build --symlink-install
source ~/rokae_ws/install/setup.bash

# RViz model preview:
ros2 launch rokae_ar5_bimanual_description display.launch.py

# MoveIt 2 demo with fake hardware:
ros2 launch rokae_ar5_bimanual_moveit_config demo.launch.py use_fake_hardware:=true
```

## Tests

```bash
PYTHONPATH=/home/yhh/rokae_ar5_bimanual/src pytest tests/test_assets.py -v
```
