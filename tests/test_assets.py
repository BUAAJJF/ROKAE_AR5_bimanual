"""Physics, kinematics, IK, and ROS 2 package audits for ROKAE AR5 bimanual assets."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mink
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
MJCF_DIR = ASSETS_DIR / "mjcf"
URDF_DIR = ASSETS_DIR / "urdf"
MESHES_DIR = ASSETS_DIR / "meshes"
ROS2_DIR = REPO_ROOT / "ros2"

BIMANUAL_MJCF = MJCF_DIR / "rokae_ar5_bimanual.xml"
SCENE_MJCF = MJCF_DIR / "scene_bimanual.xml"
ASSETS_MJCF = MJCF_DIR / "assets.xml"
BIMANUAL_URDF = URDF_DIR / "rokae_ar5_bimanual.urdf"

LEFT_JOINTS = [f"left_joint_{i}" for i in range(1, 8)]
RIGHT_JOINTS = [f"right_joint_{i}" for i in range(1, 8)]
ALL_JOINTS = LEFT_JOINTS + RIGHT_JOINTS

LEFT_MOVING_LINKS = [f"left_link_{i}" for i in range(1, 8)]
RIGHT_MOVING_LINKS = [f"right_link_{i}" for i in range(1, 8)]
ALL_MOVING_LINKS = LEFT_MOVING_LINKS + RIGHT_MOVING_LINKS


def _parse_floats(text: str | None, default: list[float]) -> np.ndarray:
    if text is None:
        return np.array(default, dtype=np.float64)
    return np.array([float(v) for v in text.split()], dtype=np.float64)


def _origin_to_tf(origin_elem: ET.Element | None) -> np.ndarray:
    tf = np.eye(4, dtype=np.float64)
    if origin_elem is None:
        return tf
    xyz = _parse_floats(origin_elem.attrib.get("xyz"), [0.0, 0.0, 0.0])
    rpy = _parse_floats(origin_elem.attrib.get("rpy"), [0.0, 0.0, 0.0])
    # URDF rpy uses extrinsic XYZ (fixed-axis roll, pitch, yaw).
    tf[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    tf[:3, 3] = xyz
    return tf


def _parse_urdf(urdf_path: Path) -> dict:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = [el.attrib["name"] for el in root.findall("link")]
    link_inertias: dict[str, np.ndarray] = {}
    mesh_files: list[str] = []

    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        inertial_el = link_el.find("inertial")
        if inertial_el is not None:
            iner = inertial_el.find("inertia")
            assert iner is not None
            ixx = float(iner.attrib["ixx"])
            ixy = float(iner.attrib["ixy"])
            ixz = float(iner.attrib["ixz"])
            iyy = float(iner.attrib["iyy"])
            iyz = float(iner.attrib["iyz"])
            izz = float(iner.attrib["izz"])
            mat = np.array(
                [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
                dtype=np.float64,
            )
            link_inertias[lname] = mat
        for mesh_el in link_el.findall(".//mesh"):
            mesh_files.append(mesh_el.attrib["filename"])

    joints: list[dict] = []
    children_map: dict[str, list[dict]] = {}
    child_links: set[str] = set()
    for j_el in root.findall("joint"):
        jinfo = {
            "name": j_el.attrib["name"],
            "type": j_el.attrib["type"],
            "parent": j_el.find("parent").attrib["link"],
            "child": j_el.find("child").attrib["link"],
            "tf_origin": _origin_to_tf(j_el.find("origin")),
        }
        axis_el = j_el.find("axis")
        axis = _parse_floats(
            axis_el.attrib.get("xyz") if axis_el is not None else None,
            [1.0, 0.0, 0.0],
        )
        jinfo["axis"] = axis / np.linalg.norm(axis)
        limit_el = j_el.find("limit")
        if limit_el is not None:
            jinfo["lower"] = float(limit_el.attrib.get("lower", "0.0"))
            jinfo["upper"] = float(limit_el.attrib.get("upper", "0.0"))
            jinfo["velocity"] = float(limit_el.attrib.get("velocity", "0.0"))
            jinfo["effort"] = float(limit_el.attrib.get("effort", "0.0"))
        joints.append(jinfo)
        children_map.setdefault(jinfo["parent"], []).append(jinfo)
        child_links.add(jinfo["child"])

    root_links = [lnk for lnk in links if lnk not in child_links]
    assert len(root_links) == 1, f"Expected single URDF root link, got {root_links}"
    return {
        "links": links,
        "link_inertias": link_inertias,
        "mesh_files": mesh_files,
        "joints": joints,
        "joints_by_name": {j["name"]: j for j in joints},
        "children_map": children_map,
        "root_link": root_links[0],
    }


def _urdf_fk(urdf: dict, q_map: dict[str, float]) -> dict[str, np.ndarray]:
    transforms: dict[str, np.ndarray] = {urdf["root_link"]: np.eye(4, dtype=np.float64)}
    stack = [urdf["root_link"]]
    while stack:
        parent = stack.pop()
        tf_parent = transforms[parent]
        for j in urdf["children_map"].get(parent, []):
            tf_motion = np.eye(4, dtype=np.float64)
            if j["type"] in ("revolute", "continuous"):
                angle = q_map[j["name"]]
                tf_motion[:3, :3] = Rotation.from_rotvec(j["axis"] * angle).as_matrix()
            elif j["type"] == "prismatic":
                tf_motion[:3, 3] = j["axis"] * q_map[j["name"]]
            transforms[j["child"]] = tf_parent @ j["tf_origin"] @ tf_motion
            stack.append(j["child"])
    return transforms


def _urdf_chain_joints(urdf: dict, base_link: str, tip_link: str) -> list[str]:
    parent_map = {j["child"]: j for j in urdf["joints"]}
    chain: list[str] = []
    cur = tip_link
    while cur != base_link:
        assert cur in parent_map, f"Broken chain from {base_link} to {tip_link} at {cur}"
        j = parent_map[cur]
        if j["type"] != "fixed":
            chain.append(j["name"])
        cur = j["parent"]
    chain.reverse()
    return chain


def _keyframe_qpos(model: mujoco.MjModel, name: str) -> np.ndarray:
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    assert kid >= 0, f"Missing keyframe {name}"
    return model.key_qpos[kid].copy()


def _make_forward_down_rotation(z_dir: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    z = np.asarray(z_dir, dtype=np.float64)
    z = z / np.linalg.norm(z)
    y = np.asarray(y_hint, dtype=np.float64)
    y = y - np.dot(y, z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    rot = np.column_stack([x, y, z])
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-12)
    return rot


def _mjcf_mesh_paths(assets_xml: Path) -> list[Path]:
    # Resolve meshdir from the bimanual MJCF that includes assets.xml.
    parent_root = ET.parse(BIMANUAL_MJCF).getroot()
    compiler = parent_root.find("compiler")
    meshdir = compiler.attrib.get("meshdir", ".") if compiler is not None else "."
    base_dir = (MJCF_DIR / meshdir).resolve()
    assets_root = ET.parse(assets_xml).getroot()
    return [base_dir / el.attrib["file"] for el in assets_root.findall("./asset/mesh")]


# ---------------------------------------------------------------------------
# 1. MJCF compilation & physical invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected_nq", "expected_nv", "expected_nu"),
    [
        ("rokae_ar5_left.xml", 7, 7, 7),
        ("rokae_ar5_right.xml", 7, 7, 7),
        ("rokae_ar5_bimanual.xml", 14, 14, 14),
        ("scene_bimanual.xml", 14, 14, 14),
    ],
)
def test_mjcf_compiles_with_expected_dims_and_positive_inertia(
    filename: str, expected_nq: int, expected_nv: int, expected_nu: int
) -> None:
    model = mujoco.MjModel.from_xml_path(str(MJCF_DIR / filename))
    assert (model.nq, model.nv, model.nu) == (expected_nq, expected_nv, expected_nu)

    for body_id in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        mass = float(model.body_mass[body_id])
        if bname == "world_mount" and filename in ("rokae_ar5_left.xml", "rokae_ar5_right.xml"):
            assert mass == 0.0
            continue
        assert mass > 0.0, f"{filename}: body {bname} has non-positive mass {mass}"
        assert np.all(model.body_inertia[body_id] > 0.0), (
            f"{filename}: body {bname} has non-positive inertia {model.body_inertia[body_id]}"
        )


def test_bimanual_moving_arm_mass_and_urdf_inertia_pd() -> None:
    model = mujoco.MjModel.from_xml_path(str(BIMANUAL_MJCF))
    moving_mass = sum(
        float(model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)])
        for name in ALL_MOVING_LINKS
    )
    assert abs(moving_mass - 18.932) < 1e-3, f"Unexpected moving mass: {moving_mass:.6f} kg"

    urdf = _parse_urdf(BIMANUAL_URDF)
    for lname, mat in urdf["link_inertias"].items():
        eigvals = np.linalg.eigvalsh(mat)
        assert np.all(eigvals > 0.0), f"URDF link {lname} inertia not PD: {eigvals}"
        assert eigvals[0] + eigvals[1] > eigvals[2] - 1e-9, (
            f"URDF link {lname} violates triangle inequality: {eigvals}"
        )


@pytest.mark.parametrize(
    ("filename", "keyframes"),
    [
        ("rokae_ar5_bimanual.xml", ("t_pose", "home", "photo_pose")),
        ("scene_bimanual.xml", ("t_pose", "home")),
    ],
)
def test_keyframes_collision_free(filename: str, keyframes: tuple[str, ...]) -> None:
    model = mujoco.MjModel.from_xml_path(str(MJCF_DIR / filename))
    data = mujoco.MjData(model)
    for key_name in keyframes:
        kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
        assert kid >= 0, f"{filename}: missing keyframe {key_name}"
        mujoco.mj_resetDataKeyframe(model, data, kid)
        mujoco.mj_forward(model, data)
        assert data.ncon == 0, f"{filename} keyframe {key_name} has {data.ncon} contacts"


def test_home_pd_hold_500_steps() -> None:
    model = mujoco.MjModel.from_xml_path(str(BIMANUAL_MJCF))
    assert np.isclose(model.opt.timestep, 0.002, atol=1e-9)
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    q_home = data.qpos.copy()
    data.ctrl[:] = q_home

    for _ in range(500):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert np.all(np.isfinite(data.qacc))
    max_drift = float(np.max(np.abs(data.qpos - q_home)))
    assert max_drift < 0.05, f"PD hold drifted by {max_drift:.6f} rad"


# ---------------------------------------------------------------------------
# 2. URDF vs MJCF forward kinematics parity
# ---------------------------------------------------------------------------


def test_urdf_vs_mjcf_fk_parity_random_poses() -> None:
    urdf = _parse_urdf(BIMANUAL_URDF)
    model = mujoco.MjModel.from_xml_path(str(BIMANUAL_MJCF))
    data = mujoco.MjData(model)

    lows = np.array([urdf["joints_by_name"][j]["lower"] for j in ALL_JOINTS], dtype=np.float64)
    highs = np.array([urdf["joints_by_name"][j]["upper"] for j in ALL_JOINTS], dtype=np.float64)
    qpos_indices = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ALL_JOINTS]
    )
    body_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ALL_MOVING_LINKS
    }

    rng = np.random.default_rng(20261225)
    max_pos_err = 0.0
    max_rot_err = 0.0
    for _ in range(20):
        q = rng.uniform(lows, highs)
        data.qpos[qpos_indices] = q
        mujoco.mj_kinematics(model, data)

        tf_map = _urdf_fk(urdf, dict(zip(ALL_JOINTS, q.tolist())))
        for name, bid in body_ids.items():
            pos_err = float(np.linalg.norm(tf_map[name][:3, 3] - data.xpos[bid]))
            rot_err = float(np.linalg.norm(tf_map[name][:3, :3] - data.xmat[bid].reshape(3, 3), ord="fro"))
            max_pos_err = max(max_pos_err, pos_err)
            max_rot_err = max(max_rot_err, rot_err)

        for site_name in ("left_tcp", "right_tcp"):
            site = data.site(site_name)
            pos_err = float(np.linalg.norm(tf_map[site_name][:3, 3] - site.xpos))
            rot_err = float(np.linalg.norm(tf_map[site_name][:3, :3] - site.xmat.reshape(3, 3), ord="fro"))
            max_pos_err = max(max_pos_err, pos_err)
            max_rot_err = max(max_rot_err, rot_err)

    assert max_pos_err < 1e-6, f"Max FK position error {max_pos_err:.3e} m >= 1e-6 m"
    assert max_rot_err < 1e-6, f"Max FK rotation Frobenius error {max_rot_err:.3e} >= 1e-6"


# ---------------------------------------------------------------------------
# 3. Sagittal mirror symmetry & flexion direction
# ---------------------------------------------------------------------------


def test_t_pose_home_symmetry_and_flexion_direction() -> None:
    model = mujoco.MjModel.from_xml_path(str(BIMANUAL_MJCF))
    data = mujoco.MjData(model)
    stand_params = yaml.safe_load((REPO_ROOT / "config" / "stand_params.yaml").read_text(encoding="utf-8"))
    left_mount = stand_params["arms"]["left"]["mount_xyz"]
    right_mount = stand_params["arms"]["right"]["mount_xyz"]
    # Official AR5-5_08 arm length from arm_base z=0 to TCP: 0.1745 + 0.332 + 0.278 + 0.090 = 0.8745 m
    arm_reach = 0.8745

    # t_pose exact span check derived from stand_params.yaml.
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "t_pose"))
    mujoco.mj_kinematics(model, data)
    left_t = data.site("left_tcp").xpos.copy()
    right_t = data.site("right_tcp").xpos.copy()
    np.testing.assert_allclose(left_t, [left_mount[0], abs(left_mount[1]) + arm_reach, left_mount[2]], atol=1e-4)
    np.testing.assert_allclose(right_t, [right_mount[0], -(abs(right_mount[1]) + arm_reach), right_mount[2]], atol=1e-4)

    # home sagittal mirror symmetry.
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
    mujoco.mj_kinematics(model, data)
    left_h = data.site("left_tcp").xpos.copy()
    right_h = data.site("right_tcp").xpos.copy()
    np.testing.assert_allclose(left_h, [right_h[0], -right_h[1], right_h[2]], atol=1e-4)

    # Positive joint_2 and joint_4 move both left and right TCPs strictly toward +X_world.
    for side in ("left", "right"):
        base_tcp = left_t if side == "left" else right_t
        for j_suffix in ("joint_2", "joint_4"):
            jname = f"{side}_{j_suffix}"
            qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)]
            data.qpos[:] = 0.0
            data.qpos[qadr] = 0.2
            mujoco.mj_kinematics(model, data)
            dx = float(data.site(f"{side}_tcp").xpos[0] - base_tcp[0])
            assert dx > 0.05, f"+0.2 rad on {jname} produced dx={dx:.6f} m (expected strictly > 0)"


# ---------------------------------------------------------------------------
# 4. Mink bimanual 6-DOF SE(3) differential IK
# ---------------------------------------------------------------------------


def test_mink_bimanual_se3_ik() -> None:
    model = mujoco.MjModel.from_xml_path(str(BIMANUAL_MJCF))
    q_home = _keyframe_qpos(model, "home")
    configuration = mink.Configuration(model)
    configuration.update(q_home)

    target_rot_l = _make_forward_down_rotation(z_dir=[1.0, 0.0, -1.0], y_hint=[0.0, 1.0, 0.0])
    target_rot_r = _make_forward_down_rotation(z_dir=[1.0, 0.0, -1.0], y_hint=[0.0, 1.0, 0.0])
    target_se3 = {
        "left_tcp": mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(target_rot_l), np.array([0.45, 0.20, 1.00])
        ),
        "right_tcp": mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(target_rot_r), np.array([0.45, -0.20, 1.00])
        ),
    }

    tasks = [
        mink.FrameTask(
            frame_name="left_tcp",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1e-2,
        ),
        mink.FrameTask(
            frame_name="right_tcp",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1e-2,
        ),
        mink.PostureTask(model, cost=1e-3),
    ]
    tasks[0].set_target(target_se3["left_tcp"])
    tasks[1].set_target(target_se3["right_tcp"])
    tasks[2].set_target(q_home)
    limits = [mink.ConfigurationLimit(model)]

    dt = 0.05
    for _ in range(250):
        vel = mink.solve_ik(
            configuration,
            tasks,
            dt=dt,
            solver="daqp",
            damping=1e-2,
            limits=limits,
        )
        configuration.integrate_inplace(vel, dt)
        errs = [
            (
                float(np.linalg.norm(configuration.get_transform_frame_to_world(name, "site").translation() - tgt.translation())),
                float(np.linalg.norm(configuration.get_transform_frame_to_world(name, "site").rotation().minus(tgt.rotation()))),
            )
            for name, tgt in target_se3.items()
        ]
        if all(pe < 1e-5 and oe < 1e-5 for pe, oe in errs):
            break

    data = mujoco.MjData(model)
    data.qpos[:] = configuration.q
    mujoco.mj_forward(model, data)

    for name, tgt in target_se3.items():
        site = data.site(name)
        pos_err = float(np.linalg.norm(site.xpos - tgt.translation()))
        ori_err = float(
            Rotation.from_matrix(tgt.rotation().as_matrix().T @ site.xmat.reshape(3, 3)).magnitude()
        )
        assert pos_err < 1e-3, f"Mink IK {name} pos error {pos_err:.3e} m >= 1e-3 m"
        assert ori_err < 1e-2, f"Mink IK {name} ori error {ori_err:.3e} rad >= 1e-2 rad"

    assert data.ncon == 0, f"Mink IK solution has {data.ncon} contacts"


# ---------------------------------------------------------------------------
# 5. ROS 2 Humble & MoveIt 2 package audit
# ---------------------------------------------------------------------------


def test_ros2_package_and_mesh_audit() -> None:
    urdf = _parse_urdf(BIMANUAL_URDF)
    urdf_rev_joints = [j["name"] for j in urdf["joints"] if j["type"] != "fixed"]
    assert urdf_rev_joints == ALL_JOINTS
    urdf_links = set(urdf["links"])

    mjcf_model = mujoco.MjModel.from_xml_path(str(BIMANUAL_MJCF))
    q_home = _keyframe_qpos(mjcf_model, "home")
    home_map = dict(zip(ALL_JOINTS, q_home.tolist()))

    # All XML/xacro/SRDF/YAML files under ros2/ must parse cleanly and contain zero upstream bugs.
    for path in sorted(ROS2_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in (".xml", ".xacro", ".srdf"):
            ET.parse(path)
        elif path.suffix in (".yaml", ".yml"):
            yaml.safe_load(path.read_text(encoding="utf-8"))
        if path.suffix in (".xml", ".xacro", ".srdf", ".yaml", ".yml", ".py", ".txt", ".rviz"):
            text = path.read_text(encoding="utf-8")
            assert "xmate_joint_7" not in text, f"Found upstream bug xmate_joint_7 in {path}"
            assert 'scale=".001' not in text, f'Found upstream bug scale=".001 in {path}'
            assert "scale='.001" not in text, f"Found upstream bug scale='.001 in {path}"

    cfg_dir = ROS2_DIR / "rokae_ar5_bimanual_moveit_config" / "config"
    desc_urdf_dir = ROS2_DIR / "rokae_ar5_bimanual_description" / "urdf"

    # SRDF audit.
    srdf_root = ET.parse(cfg_dir / "rokae_ar5_bimanual.srdf").getroot()
    groups = {g.attrib["name"]: g for g in srdf_root.findall("group")}
    assert set(("left_arm", "right_arm", "dual_arms")).issubset(groups.keys())
    left_chain = groups["left_arm"].find("chain")
    right_chain = groups["right_arm"].find("chain")
    assert left_chain is not None and (left_chain.attrib["base_link"], left_chain.attrib["tip_link"]) == (
        "left_arm_base",
        "left_tcp",
    )
    assert right_chain is not None and (right_chain.attrib["base_link"], right_chain.attrib["tip_link"]) == (
        "right_arm_base",
        "right_tcp",
    )
    assert _urdf_chain_joints(urdf, "left_arm_base", "left_tcp") == LEFT_JOINTS
    assert _urdf_chain_joints(urdf, "right_arm_base", "right_tcp") == RIGHT_JOINTS
    dual_subgroups = {el.attrib["name"] for el in groups["dual_arms"].findall("group")}
    assert dual_subgroups == {"left_arm", "right_arm"}

    for gs in srdf_root.findall("group_state"):
        gname = gs.attrib["group"]
        sname = gs.attrib["name"]
        jvals = {j.attrib["name"]: float(j.attrib["value"]) for j in gs.findall("joint")}
        expected = {"left_arm": LEFT_JOINTS, "right_arm": RIGHT_JOINTS, "dual_arms": ALL_JOINTS}[gname]
        assert list(jvals.keys()) == expected, f"SRDF {gname}/{sname} joint mismatch: {list(jvals.keys())}"
        if sname == "home":
            for jn, val in jvals.items():
                assert abs(val - home_map[jn]) < 1e-5, f"SRDF home mismatch on {jn}: {val} vs {home_map[jn]}"
        elif sname == "t_pose":
            for jn, val in jvals.items():
                assert abs(val) < 1e-9, f"SRDF t_pose non-zero on {jn}: {val}"

    for dc in srdf_root.findall("disable_collisions"):
        assert dc.attrib["link1"] in urdf_links, f"SRDF unknown link1 {dc.attrib['link1']}"
        assert dc.attrib["link2"] in urdf_links, f"SRDF unknown link2 {dc.attrib['link2']}"

    # ros2_controllers.yaml audit.
    ros2_ctrl = yaml.safe_load((cfg_dir / "ros2_controllers.yaml").read_text(encoding="utf-8"))
    rc_left = ros2_ctrl["left_arm_controller"]["ros__parameters"]["joints"]
    rc_right = ros2_ctrl["right_arm_controller"]["ros__parameters"]["joints"]
    assert rc_left == LEFT_JOINTS
    assert rc_right == RIGHT_JOINTS

    # moveit_controllers.yaml audit.
    moveit_ctrl = yaml.safe_load((cfg_dir / "moveit_controllers.yaml").read_text(encoding="utf-8"))
    mcm = moveit_ctrl["moveit_simple_controller_manager"]
    assert mcm["controller_names"] == ["left_arm_controller", "right_arm_controller"]
    assert mcm["left_arm_controller"]["joints"] == LEFT_JOINTS
    assert mcm["right_arm_controller"]["joints"] == RIGHT_JOINTS

    # joint_limits.yaml audit.
    jl = yaml.safe_load((cfg_dir / "joint_limits.yaml").read_text(encoding="utf-8"))["joint_limits"]
    assert list(jl.keys()) == ALL_JOINTS
    for jn in ALL_JOINTS:
        urdf_vel = urdf["joints_by_name"][jn]["velocity"]
        assert abs(float(jl[jn]["max_velocity"]) - urdf_vel) < 1e-5, (
            f"Velocity limit mismatch for {jn}: {jl[jn]['max_velocity']} vs {urdf_vel}"
        )

    # initial_positions.yaml audit.
    init_pos = yaml.safe_load((cfg_dir / "initial_positions.yaml").read_text(encoding="utf-8"))["initial_positions"]
    assert list(init_pos.keys()) == ALL_JOINTS
    for jn in ALL_JOINTS:
        assert abs(float(init_pos[jn]) - home_map[jn]) < 1e-5, (
            f"initial_positions mismatch for {jn}: {init_pos[jn]} vs {home_map[jn]}"
        )

    # rokae_ar5_bimanual.ros2_control.xacro audit.
    r2c_root = ET.parse(desc_urdf_dir / "rokae_ar5_bimanual.ros2_control.xacro").getroot()
    ns = {"xacro": "http://www.ros.org/wiki/xacro"}
    r2c_systems = {el.attrib["name"]: [j.attrib["name"] for j in el.findall("joint")] for el in r2c_root.findall(".//ros2_control", ns)}
    assert r2c_systems["rokae_ar5_left_system"] == LEFT_JOINTS
    assert r2c_systems["rokae_ar5_right_system"] == RIGHT_JOINTS

    # Mesh existence audit across URDF, MJCF assets.xml, and ROS 2 xacro files.
    for rel_mesh in urdf["mesh_files"]:
        mesh_path = (URDF_DIR / rel_mesh).resolve()
        assert mesh_path.is_file(), f"Missing URDF mesh: {mesh_path}"

    for mesh_path in _mjcf_mesh_paths(ASSETS_MJCF):
        assert mesh_path.is_file(), f"Missing MJCF mesh: {mesh_path}"

    pkg_prefix = "package://rokae_ar5_bimanual_description/meshes/"
    for xacro_path in sorted(desc_urdf_dir.glob("*.xacro")):
        xroot = ET.parse(xacro_path).getroot()
        for mesh_el in xroot.findall(".//mesh"):
            fname = mesh_el.attrib["filename"]
            assert fname.startswith(pkg_prefix), f"Unexpected xacro mesh URI in {xacro_path}: {fname}"
            mesh_path = MESHES_DIR / fname[len(pkg_prefix):]
            assert mesh_path.is_file(), f"Missing xacro mesh: {mesh_path}"
