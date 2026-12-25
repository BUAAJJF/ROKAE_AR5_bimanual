#!/usr/bin/env python3
"""Render headless MuJoCo preview PNGs for ROKAE AR5 bimanual assets."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
MJCF_DIR = REPO_ROOT / "assets" / "mjcf"
OUT_DIR = REPO_ROOT / "assets" / "previews"

WIDTH = 1280
HEIGHT = 960


def make_camera(eye: tuple[float, float, float], target: tuple[float, float, float]) -> mujoco.MjvCamera:
    """Create a free MjvCamera positioned at eye looking toward target."""
    eye_v = np.asarray(eye, dtype=np.float64)
    target_v = np.asarray(target, dtype=np.float64)
    forward = target_v - eye_v
    dist = float(np.linalg.norm(forward))
    if dist < 1e-9:
        raise ValueError("Camera eye and target must differ.")
    forward /= dist

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target_v
    cam.distance = dist
    cam.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    cam.elevation = float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0))))
    return cam


def load_studio_model(xml_path: Path, offwidth: int = WIDTH, offheight: int = HEIGHT) -> mujoco.MjModel:
    """Load standalone robot MJCF with bright studio lighting and a non-colliding floor."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, offwidth)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, offheight)
    spec.visual.headlight.diffuse[:] = [0.42, 0.43, 0.45]
    spec.visual.headlight.ambient[:] = [0.22, 0.23, 0.25]
    spec.visual.headlight.specular[:] = [0.16, 0.16, 0.16]
    spec.visual.rgba.haze[:] = [0.76, 0.80, 0.85, 1.0]

    sky = spec.add_texture()
    sky.name = "studio_sky"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1[:] = [0.84, 0.87, 0.91]
    sky.rgb2[:] = [0.62, 0.68, 0.76]
    sky.width = 512
    sky.height = 512

    floor_tex = spec.add_texture()
    floor_tex.name = "studio_floor_tex"
    floor_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    floor_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    floor_tex.rgb1[:] = [0.78, 0.80, 0.83]
    floor_tex.rgb2[:] = [0.69, 0.71, 0.75]
    floor_tex.mark = mujoco.mjtMark.mjMARK_EDGE
    floor_tex.markrgb[:] = [0.56, 0.59, 0.63]
    floor_tex.width = 512
    floor_tex.height = 512

    floor_mat = spec.add_material()
    floor_mat.name = "studio_floor_mat"
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_floor_tex"
    floor_mat.texrepeat[:] = [6.0, 6.0]
    floor_mat.texuniform = True
    floor_mat.reflectance = 0.05

    floor = spec.worldbody.add_geom()
    floor.name = "studio_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size[:] = [4.0, 4.0, 0.05]
    floor.material = "studio_floor_mat"
    floor.group = 0
    floor.contype = 0
    floor.conaffinity = 0

    key_light = spec.worldbody.add_light()
    key_light.pos[:] = [-2.2, -1.6, 3.0]
    key_light.dir[:] = [0.65, 0.45, -0.70]
    key_light.diffuse[:] = [0.58, 0.57, 0.55]
    key_light.castshadow = True

    fill_light = spec.worldbody.add_light()
    fill_light.pos[:] = [2.0, 1.8, 2.5]
    fill_light.dir[:] = [-0.6, -0.5, -0.65]
    fill_light.diffuse[:] = [0.28, 0.30, 0.34]
    fill_light.castshadow = False

    return spec.compile()


def load_scene_model(xml_path: Path, offwidth: int = WIDTH, offheight: int = HEIGHT) -> mujoco.MjModel:
    """Load a scene MJCF and ensure offscreen framebuffer fits requested resolution."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, offwidth)
    model.vis.global_.offheight = max(model.vis.global_.offheight, offheight)
    return model


def render_view(
    model: mujoco.MjModel,
    keyframe_name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    out_path: Path,
    show_collision: bool = False,
    transparent_visuals: bool = False,
    show_sites: bool = False,
) -> tuple[int, float, float]:
    """Reset model to keyframe, render offscreen PNG, validate non-blank output."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name)
    if key_id < 0:
        raise ValueError(f"Keyframe '{keyframe_name}' not found in model '{model.names}'.")

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    vopt = mujoco.MjvOption()
    vopt.geomgroup[:] = [1, 1, 1, 1 if show_collision else 0, 0, 0]
    vopt.sitegroup[:] = [1, 1, 1, 1, 1 if show_sites else 0, 0]
    if transparent_visuals:
        vopt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1

    cam = make_camera(eye, target)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    try:
        renderer.update_scene(data, camera=cam, scene_option=vopt)
        ngeom = int(renderer.scene.ngeom)
        rgb = renderer.render()
    finally:
        renderer.close()

    if ngeom <= 0:
        raise RuntimeError(f"Rendered scene for {out_path.name} has ngeom={ngeom}.")
    std_val = float(rgb.std())
    mean_val = float(rgb.mean())
    if std_val < 1.0:
        raise RuntimeError(f"Rendered image {out_path.name} appears blank (mean={mean_val:.2f}, std={std_val:.2f}).")

    Image.fromarray(rgb).save(out_path)
    return ngeom, mean_val, std_val


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    robot_xml = MJCF_DIR / "rokae_ar5_bimanual.xml"
    scene_xml = MJCF_DIR / "scene_bimanual.xml"

    studio_model = load_studio_model(robot_xml)
    scene_model = load_scene_model(scene_xml)

    specs = [
        {
            "model": studio_model,
            "keyframe": "photo_pose",
            "eye": (-2.40, -0.65, 1.32),
            "target": (0.0, 0.0, 0.92),
            "out": OUT_DIR / "photo_pose_back_view.png",
            "show_collision": False,
            "transparent_visuals": False,
            "show_sites": False,
        },
        {
            "model": scene_model,
            "keyframe": "home",
            "eye": (1.55, -1.15, 1.60),
            "target": (0.28, 0.0, 1.00),
            "out": OUT_DIR / "home_pose_front_3q.png",
            "show_collision": False,
            "transparent_visuals": False,
            "show_sites": False,
        },
        {
            "model": scene_model,
            "keyframe": "t_pose",
            "eye": (2.10, 0.0, 1.33),
            "target": (0.0, 0.0, 1.08),
            "out": OUT_DIR / "t_pose_front.png",
            "show_collision": False,
            "transparent_visuals": False,
            "show_sites": False,
        },
        {
            "model": studio_model,
            "keyframe": "home",
            "eye": (1.70, -1.35, 1.45),
            "target": (0.10, 0.0, 0.85),
            "out": OUT_DIR / "collision_geoms_view.png",
            "show_collision": True,
            "transparent_visuals": True,
            "show_sites": True,
        },
        {
            "model": studio_model,
            "keyframe": "t_pose",
            "eye": (-0.42, -0.32, 1.42),
            "target": (0.0, 0.0, 1.31),
            "out": OUT_DIR / "shoulder_mount_closeup.png",
            "show_collision": False,
            "transparent_visuals": False,
            "show_sites": False,
        },
    ]

    for s in specs:
        ngeom, mean_val, std_val = render_view(
            model=s["model"],
            keyframe_name=s["keyframe"],
            eye=s["eye"],
            target=s["target"],
            out_path=s["out"],
            show_collision=s["show_collision"],
            transparent_visuals=s["transparent_visuals"],
            show_sites=s["show_sites"],
        )
        print(
            f"Rendered {s['out'].name}: {WIDTH}x{HEIGHT}, "
            f"ngeom={ngeom}, mean={mean_val:.2f}, std={std_val:.2f}"
        )


if __name__ == "__main__":
    main()
