from pathlib import Path
import mujoco
import numpy as np


UR5E_XML_PATH = Path(__file__).resolve().parent / "assets" / "universal_robots_ur5e" / "ur5e.xml"
END_EFFECTOR_XML_PATH = Path(__file__).resolve().parent / "assets" / "end_effector.xml"

UR5E_PREFIX = "ur5e_"
EE_PREFIX = "ee_"

UR5E_JOINT_NAMES = (
    "ur5e_shoulder_pan_joint",
    "ur5e_shoulder_lift_joint",
    "ur5e_elbow_joint",
    "ur5e_wrist_1_joint",
    "ur5e_wrist_2_joint",
    "ur5e_wrist_3_joint",
)

UR5E_ACTUATOR_NAMES = (
    "ur5e_shoulder_pan",
    "ur5e_shoulder_lift",
    "ur5e_elbow",
    "ur5e_wrist_1",
    "ur5e_wrist_2",
    "ur5e_wrist_3",
)


def attach_ur5e(
    spec: mujoco.MjSpec,
    base_pos: tuple[float, float, float] = (-0.5, 0.0, 0.0),
) -> mujoco.MjsBody:
    """Attach the Menagerie UR5e 6-DOF arm and CFRP end-effector to `spec`."""
    ur5e_spec = mujoco.MjSpec.from_file(str(UR5E_XML_PATH))
    ur5e_spec.option.integrator = spec.option.integrator
    base_frame = spec.worldbody.add_frame()
    base_frame.pos = list(base_pos)
    spec.attach(ur5e_spec, prefix=UR5E_PREFIX, frame=base_frame)

    wrist_3 = spec.body(f"{UR5E_PREFIX}wrist_3_link")
    ee_frame = wrist_3.add_frame()
    ee_frame.pos = [0.0, 0.1, 0.0]
    ee_frame.quat = [-0.70710678, 0.70710678, 0.0, 0.0]
    ee_spec = mujoco.MjSpec.from_file(str(END_EFFECTOR_XML_PATH))
    spec.attach(ee_spec, prefix=EE_PREFIX, frame=ee_frame)

    return spec.body(f"{UR5E_PREFIX}base")


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    site_name: str = f"{EE_PREFIX}roller_site",
    max_iters: int = 100,
) -> np.ndarray:
    """Solve 3D position IK for the UR5e arm using damped least-squares."""
    target_pos = np.asarray(target_pos, dtype=np.float64)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise ValueError(f"Site '{site_name}' not found in model.")

    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in UR5E_JOINT_NAMES]
    qpos_idx = np.array([model.jnt_qposadr[jid] for jid in joint_ids], dtype=int)
    dof_idx = np.array([model.jnt_dofadr[jid] for jid in joint_ids], dtype=int)
    q_min = np.array([model.jnt_range[jid, 0] for jid in joint_ids], dtype=np.float64)
    q_max = np.array([model.jnt_range[jid, 1] for jid in joint_ids], dtype=np.float64)

    # Seed away from straight-arm singularity if starting at all zeros
    if np.linalg.norm(data.qpos[qpos_idx]) < 1e-6:
        data.qpos[qpos_idx] = np.array([3.14159, -1.57, 1.57, -1.57, -1.57, 1.5708])

    mujoco.mj_forward(model, data)

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    damping = 1e-3
    step_limit = 0.25

    for _ in range(max_iters):
        err = target_pos - data.site_xpos[site_id]
        if np.linalg.norm(err) < 1e-4:
            break

        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        J = jacp[:, dof_idx]

        # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 err
        jjt = J @ J.T + (damping ** 2) * np.eye(3)
        dq = J.T @ np.linalg.solve(jjt, err)

        norm_dq = np.linalg.norm(dq)
        if norm_dq > step_limit:
            dq = dq * (step_limit / norm_dq)

        data.qpos[qpos_idx] = np.clip(data.qpos[qpos_idx] + dq, q_min, q_max)
        mujoco.mj_forward(model, data)

    return data.qpos[qpos_idx].copy()
