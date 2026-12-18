import mujoco
import numpy as np

from src.sim.robot import EE_PREFIX, UR5E_JOINT_NAMES, attach_ur5e, solve_ik
from src.sim.scene import build_base_spec


def _compile_robot_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = build_base_spec()
    attach_ur5e(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_ur5e_and_end_effector_compile():
    model, _ = _compile_robot_scene()

    for jname in UR5E_JOINT_NAMES:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname) >= 0

    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{EE_PREFIX}roller") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{EE_PREFIX}roller_site") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{EE_PREFIX}gripper_site") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{EE_PREFIX}roller_touch") >= 0


def test_solve_ik_reaches_mold_points():
    model, data = _compile_robot_scene()
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{EE_PREFIX}roller_site")

    mold_targets = [
        np.array([-0.15, 0.0, 0.10]),   # Ramp curve
        np.array([0.06, 0.05, 0.04]),   # Flat transition
        np.array([0.14, -0.05, 0.04]),  # L-corner horizontal flange
    ]

    for target in mold_targets:
        q = solve_ik(model, data, target, site_name=f"{EE_PREFIX}roller_site", max_iters=150)
        assert q.shape == (6,)
        err = np.linalg.norm(data.site_xpos[site_id] - target)
        assert err < 0.005, f"IK error {err:.4f} m >= 5 mm for target {target}"
