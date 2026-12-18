"""Layup control primitives for one ply: pick -> align -> tack -> sweep.

Control strategy (see SPEC.md):
  - The UR5e is position-actuated; a 6D damped-least-squares IK (tool axis down,
    yaw free to be commanded) generates joint targets each control tick.
  - pick/align carry the ply as a flat sheet held by the gripper. The held
    vertices are driven kinematically (qpos written) -- an idealised grasp.
  - tack lowers the leading edge onto the mold; only the gripper strip stays
    held while the free sheet drapes and the TackModel activates on pressure.
  - sweep releases the ply and runs the roller along the mold contour. Roller
    normal force is regulated by an integral loop on measured contact force.

Gap metric: vertex z - flex radius - mold surface z (ray cast), in meters.
"""

import functools
import math

import mujoco
import numpy as np

from src.sim.ply import RADIUS, add_ply
from src.sim.robot import (
    EE_PREFIX,
    UR5E_ACTUATOR_NAMES,
    UR5E_JOINT_NAMES,
    UR5E_PREFIX,
    attach_ur5e,
)
from src.sim.scene import build_base_spec
from src.sim.tack import TackModel

DT = 2e-4
CTRL_EVERY = 10
TACK_EVERY = 5
BASE_POS = (-0.75, 0.0, 0.0)
PLY_START = (-0.50, 0.0, 0.105)  # on the feeder table (top at z=0.10)
SEED_Q = np.array([3.14159, -1.57, 1.57, -1.57, -1.57, 1.5708])
HOVER = 0.10
GRASP_OFFSET = 0.025  # gripper site height above the held strip; keeps the roller clear
HOLD_COLS = 1  # vertex columns (at the leading edge) kept in the gripper
BRIDGE_ZONE = 0.03  # m from the mold corner checked for bridging
CORNER_X = 0.185
BRIDGE_MAX = 0.005


def build_layup_scene(ply_name="ply", ply_pos=PLY_START, orientation_deg=0.0):
    """Mold + feeder table + UR5e + one ply, compiled for flex-stable stepping."""
    spec = build_base_spec()
    spec.memory = 128 * 1024 * 1024
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.timestep = DT
    attach_ur5e(spec, base_pos=BASE_POS)
    add_ply(spec, ply_name, orientation_deg=orientation_deg, pos=ply_pos)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def build_multi_ply_scene(orientations_deg: list[float]):
    """Mold + feeder table + UR5e + stacked plies on the feeder table."""
    spec = build_base_spec()
    spec.memory = 128 * 1024 * 1024
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.timestep = DT
    attach_ur5e(spec, base_pos=BASE_POS)
    n = len(orientations_deg)
    ply_names = []
    for idx, deg in enumerate(orientations_deg):
        ply_name = f"ply_{idx}_{int(deg)}"
        ply_names.append(ply_name)
        # Stack plies so ply_0 is on top and picked first
        z = PLY_START[2] + (n - 1 - idx) * (2.5 * RADIUS)
        add_ply(spec, ply_name, orientation_deg=deg, pos=(PLY_START[0], PLY_START[1], z))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, ply_names


# --------------------------------------------------------------------------- helpers
class _Ctx:
    """Per-model cached ids."""

    def __init__(self, model, ply_name):
        self.model = model
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"{ply_name}_flex")
        self.flex_id = max(fid, 0)
        a, n = model.flex_vertadr[self.flex_id], model.flex_vertnum[self.flex_id]
        self.vadr, self.vnum = int(a), int(n)
        self.vbodies = np.array(model.flex_vertbodyid[a:a + n])
        self.jq = np.array([model.jnt_qposadr[model.body_jntadr[b]] for b in self.vbodies])
        self.jv = np.array([model.jnt_dofadr[model.body_jntadr[b]] for b in self.vbodies])
        self.parent = model.body_parentid[self.vbodies]
        jid = [model.joint(n_).id for n_ in UR5E_JOINT_NAMES]
        self.arm_q = np.array([model.jnt_qposadr[j] for j in jid])
        self.arm_dof = np.array([model.jnt_dofadr[j] for j in jid])
        self.arm_act = np.array([model.actuator(n_).id for n_ in UR5E_ACTUATOR_NAMES])
        self.grip_act = [
            model.actuator(f"{EE_PREFIX}gripper_left_act").id,
            model.actuator(f"{EE_PREFIX}gripper_right_act").id,
        ]
        self.roller_geom = model.geom(f"{EE_PREFIX}roller").id
        self.site = {
            "roller_site": model.site(f"{EE_PREFIX}roller_site").id,
            "gripper_site": model.site(f"{EE_PREFIX}gripper_site").id,
        }
        self.scratch = mujoco.MjData(model)
        self.pose = {"pos": None, "yaw": 0.0}
        self.held = None  # (vertex indices, local offsets) or None
        self.f_int = 0.0
        self.q_cmd = None
        # ideal kinematic grasp: the gripper hardware must not tug the flex by contact
        for g in (f"{EE_PREFIX}gripper_palm", f"{EE_PREFIX}finger_left_geom", f"{EE_PREFIX}finger_right_geom"):
            model.geom_contype[model.geom(g).id] = 0
            model.geom_conaffinity[model.geom(g).id] = 0
        self.log = []
        self.step_cb = None
        self.prev_tacks = []
        self.mold_body = model.body("mold").id
        # gravity-compensate the arm so position actuators do not sag
        arm = model.body(f"{UR5E_PREFIX}base").id
        for b in range(model.nbody):
            p = b
            while p > 0 and p != arm:
                p = model.body_parentid[p]
            if p == arm:
                model.body_gravcomp[b] = 1.0


@functools.lru_cache(maxsize=1)
def _mold_model():
    return build_base_spec().compile()


@functools.lru_cache(maxsize=1)
def _mold_profile():
    """Surface height vs x (the mold is extruded along y), by ray casting."""
    m = _mold_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gid = np.zeros(1, dtype=np.int32)
    vert_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mold_l_vert")
    xs = np.arange(-0.30, CORNER_X, 0.001)
    hs = np.full(len(xs), -9.0)
    for i, x in enumerate(xs):
        dist = mujoco.mj_ray(m, d, np.array([x, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]),
                             None, 1, 0, gid)
        if dist >= 0 and m.geom_bodyid[gid[0]] == m.body("mold").id and gid[0] != vert_id:
            hs[i] = 1.0 - dist
    return xs, hs


def mold_height(x, y=0.0):
    """Mold surface height at (x, y), or None outside the mold."""
    if abs(y) > 0.2:
        return None
    xs, hs = _mold_profile()
    if x < xs[0] or x > xs[-1]:
        return None
    h = float(np.interp(x, xs, hs))
    return h if h > -1 else None


def _lookahead_height(x, behind=0.03, ahead=0.01):
    """Max mold height around x (toward the sweep direction) so the roller clears steps."""
    xs = np.linspace(x - behind, x + ahead, 9)
    hs = [mold_height(v) for v in xs]
    hs = [h for h in hs if h is not None]
    return max(hs)


def _rot_target(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    x = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def _ik(ctx, data, site, pos, yaw, iters=12):
    """Pose IK (position + tool axis down + yaw) starting from the live arm state."""
    model, s = ctx.model, ctx.scratch
    s.qpos[:] = data.qpos
    s.qpos[ctx.arm_q] = ctx.q_cmd if ctx.q_cmd is not None else SEED_Q
    sid = ctx.site[site]
    rt = _rot_target(yaw)
    jac = np.zeros((6, model.nv))
    lo = model.jnt_range[:, 0][model.dof_jntid[ctx.arm_dof]]
    hi = model.jnt_range[:, 1][model.dof_jntid[ctx.arm_dof]]
    for _ in range(iters):
        mujoco.mj_kinematics(model, s)
        mujoco.mj_comPos(model, s)
        r = s.site_xmat[sid].reshape(3, 3)
        e_p = pos - s.site_xpos[sid]
        e_r = 0.5 * sum(np.cross(r[:, i], rt[:, i]) for i in range(3))
        if np.linalg.norm(e_p) < 3e-4 and np.linalg.norm(e_r) < 3e-3:
            break
        mujoco.mj_jacSite(model, s, jac[:3], jac[3:], sid)
        j = jac[:, ctx.arm_dof]
        e = np.concatenate([e_p, 0.5 * e_r])
        jw = j.copy()
        jw[3:] *= 0.5
        dq = jw.T @ np.linalg.solve(jw @ jw.T + 1e-4 * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > 0.3:
            dq *= 0.3 / n
        s.qpos[ctx.arm_q] = np.clip(s.qpos[ctx.arm_q] + dq, lo, hi)
    return s.qpos[ctx.arm_q].copy()


def _vertex_pos(ctx, data):
    return data.flexvert_xpos[ctx.vadr:ctx.vadr + ctx.vnum].copy()


def _set_vertices(ctx, data, idx, targets):
    """Kinematically place vertices (world targets) by writing their slide qpos."""
    model = ctx.model
    for i, t in zip(idx, targets):
        b, p = ctx.vbodies[i], ctx.parent[i]
        rest = data.xpos[p] + data.xmat[p].reshape(3, 3) @ model.body_pos[b]
        q = data.xmat[p].reshape(3, 3).T @ (t - rest)
        data.qpos[ctx.jq[i]:ctx.jq[i] + 3] = q
        data.qvel[ctx.jv[i]:ctx.jv[i] + 3] = 0.0


def _roller_force(ctx, data):
    model, buf, total = ctx.model, np.zeros(6), 0.0
    for ci in range(data.ncon):
        c = data.contact[ci]
        if ctx.roller_geom in c.geom:
            mujoco.mj_contactForce(model, data, ci, buf)
            total += buf[0]
    return total


def _grip_frame(ctx, data):
    sid = ctx.site["gripper_site"]
    return data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()


def _apply_hold(ctx, data):
    if ctx.held is None:
        return
    idx, local = ctx.held
    c, r = _grip_frame(ctx, data)
    _set_vertices(ctx, data, idx, c + local @ r.T)


def _step_tack(ctx, data, tack, dt):
    """Per-vertex tack update from ply-mold and ply-ply contacts, then apply adhesion.

    Flex contacts carry no vertex id, so each contact's normal force is
    assigned to the nearest ply vertex.
    """
    model = ctx.model
    pos = data.xpos[ctx.vbodies]
    normal = np.zeros(ctx.vnum)
    contact = np.zeros(ctx.vnum, bool)
    buf = np.zeros(6)
    for ci in range(data.ncon):
        c = data.contact[ci]
        if c.flex[0] != ctx.flex_id and c.flex[1] != ctx.flex_id:
            continue
        is_ply_ply = c.flex[0] >= 0 and c.flex[1] >= 0
        if not is_ply_ply:
            g = c.geom[0] if c.flex[1] == ctx.flex_id else c.geom[1]
            if g < 0 or model.geom_bodyid[g] != ctx.mold_body:
                continue
        i = int(np.argmin(np.linalg.norm(pos - c.pos, axis=1)))
        mujoco.mj_contactForce(model, data, ci, buf)
        normal[i] += buf[0]
        contact[i] = True
    # pulling an attached vertex away along +z counts as negative normal force
    pull = tack.stiffness * np.maximum(pos[:, 2] - tack.anchor[:, 2], 0) * tack.tack
    normal = np.where(tack.attached, normal - pull, normal)
    contact |= tack.attached
    tack.update(normal, contact, pos, dt)


def _apply_adhesion(ctx, data, tack):
    """Adhesion spring-damper, evaluated every physics step (stiff vs vertex mass)."""
    pos = data.xpos[ctx.vbodies]
    vel = data.qvel[ctx.jv[:, None] + np.arange(3)]
    data.xfrc_applied[ctx.vbodies, :3] = tack.forces(pos, vel)


def _tick(ctx, data, tack=None, site="gripper_site", pos=None, yaw=None, n=CTRL_EVERY):
    """Update arm targets by IK, then advance n physics steps."""
    if pos is not None:
        ctx.pose = {"pos": np.asarray(pos, float), "yaw": ctx.pose["yaw"] if yaw is None else yaw}
        ctx.q_cmd = _ik(ctx, data, site, ctx.pose["pos"], ctx.pose["yaw"])
        data.ctrl[ctx.arm_act] = ctx.q_cmd
    model = ctx.model
    for k in range(n):
        if tack is not None and k % TACK_EVERY == 0:
            _step_tack(ctx, data, tack, TACK_EVERY * DT)
        if tack is not None:
            _apply_adhesion(ctx, data, tack)
        for prev_ctx, prev_tack in ctx.prev_tacks:
            _apply_adhesion(prev_ctx, data, prev_tack)
        _apply_hold(ctx, data)
        mujoco.mj_step(model, data)
    _apply_hold(ctx, data)
    if ctx.step_cb is not None:
        ctx.step_cb()


def _move(ctx, data, tack, site, target, yaw=None, speed=0.25, min_t=0.4, per_tick=None):
    """Linear Cartesian move of `site` to `target` (m/s cap)."""
    sid = ctx.site[site]
    start = data.site_xpos[sid].copy()
    target = np.asarray(target, float)
    y0 = ctx.pose["yaw"]
    y1 = y0 if yaw is None else yaw
    dur = max(min_t, np.linalg.norm(target - start) / speed, abs(y1 - y0) / 1.0)
    steps = max(1, int(dur / (DT * CTRL_EVERY)))
    for k in range(1, steps + 1):
        a = k / steps
        a = a * a * (3 - 2 * a)
        p = start + a * (target - start)
        if per_tick is not None:
            p = per_tick(p, k / steps)
        _tick(ctx, data, tack, site, p, y0 + a * (y1 - y0))
    return data.site_xpos[sid].copy()


def _settle(ctx, data, tack, seconds):
    for _ in range(int(seconds / (DT * CTRL_EVERY))):
        _tick(ctx, data, tack)


def _init_arm(ctx, data):
    data.qpos[ctx.arm_q] = SEED_Q
    data.ctrl[ctx.arm_act] = SEED_Q
    mujoco.mj_forward(ctx.model, data)
    start = data.site_xpos[ctx.site["gripper_site"]].copy()
    ctx.pose = {"pos": start, "yaw": 0.0}
    # converge to a tool-down pose above the ply before any contact
    target = np.array([-0.40, 0.0, 0.35])
    for _ in range(600):
        _tick(ctx, data, None, "gripper_site", target, 0.0)
        if np.linalg.norm(data.site_xpos[ctx.site["gripper_site"]] - target) < 3e-3:
            break


# --------------------------------------------------------------------------- primitives
def _ctx(model, ply_name):
    key = (id(model), ply_name)
    ctx = _CTX.get(key)
    if ctx is None or ctx.model is not model:
        ctx = _CTX[key] = _Ctx(model, ply_name)
    return ctx


_CTX: dict = {}


def pick(model, data, ply_name, hover=HOVER, tack=None):
    """Move the gripper to the feeder table, close on the ply's leading (+x) edge and lift."""
    ctx = _ctx(model, ply_name)
    if ctx.pose["pos"] is None:
        _init_arm(ctx, data)
    v = _vertex_pos(ctx, data)
    edge_x = v[:, 0].max()
    strip = np.where(v[:, 0] > edge_x - 1e-6 - HOLD_COLS * 1e-9)[0]
    # strip = the leading column(s); use all vertices within one grid pitch of the edge
    pitch = np.ptp(v[:, 0]) / (math.isqrt(ctx.vnum) - 1)
    strip = np.where(v[:, 0] > edge_x - 1.2 * pitch)[0]
    grasp = np.array([edge_x - 0.5 * pitch * 0, v[strip, 1].mean(), v[:, 2].max()])
    above = grasp + np.array([0.0, 0.0, hover])
    _move(ctx, data, tack, "gripper_site", above, yaw=0.0, speed=0.4, min_t=0.25)
    _move(ctx, data, tack, "gripper_site", grasp + np.array([0.0, 0.0, GRASP_OFFSET]), speed=0.15, min_t=0.25)
    data.ctrl[ctx.grip_act] = 0.0
    # Hold only the leading-edge strip so the free sheet drapes naturally under gravity
    c, r = _grip_frame(ctx, data)
    ctx.strip = strip
    ctx.held = (strip, (v[strip] - c) @ r)
    _settle(ctx, data, tack, 0.05)
    _move(ctx, data, tack, "gripper_site", above + np.array([0.0, 0.0, 0.22]), speed=0.25, min_t=0.25)
    return ctx


def align(model, data, orientation_deg, ply_name="ply", tack=None):
    """Rotate the held ply about the vertical so its fibers sit at `orientation_deg`."""
    ctx = _ctx(model, ply_name)
    pos = ctx.pose["pos"].copy()
    _move(ctx, data, tack, "gripper_site", pos, yaw=math.radians(orientation_deg), min_t=0.4)
    _settle(ctx, data, tack, 0.05)
    return ctx


def tack(model, data, tack_model, ply_name="ply", edge_target=(0.09, 0.0), press=0.002):
    """Carry the ply over the mold and press its leading edge onto the flat flange."""
    ctx = _ctx(model, ply_name)
    ex, ey = edge_target
    h = mold_height(ex, ey)
    ply_t = RADIUS * 2  # vertex centre sits one flex radius (+ margin) above the surface
    # gripper site is offset above the held strip: keep the existing grasp offset
    v = _vertex_pos(ctx, data)
    strip_z = v[ctx.strip, 2].mean()
    offs = data.site_xpos[ctx.site["gripper_site"]][2] - strip_z
    cx = np.array([ex, ey])
    # Approach diagonally from -x so the draping tail stays over the ramp
    _move(ctx, data, None, "gripper_site", np.array([-0.20, 0.0, h + 0.28 + offs]), speed=0.35, min_t=0.25)
    hold_z = h + 0.06 + offs
    _move(ctx, data, None, "gripper_site", np.array([ex, ey, hold_z]), speed=0.20, min_t=0.25)
    _settle(ctx, data, tack_model, 0.35)
    _move(ctx, data, tack_model, "gripper_site",
          np.array([ex, ey, h + ply_t + offs - press]), speed=0.06, min_t=0.25)
    _settle(ctx, data, tack_model, 0.4)
    return ctx


def sweep(model, data, tack_model, normal_force=4.0, ply_name="ply",
          x_start=0.06, x_end=-0.22, speed=0.16, ki=2e-5, y_lanes=(0.0, -0.07, 0.07)):
    """Release the ply and roll from the tacked edge along the mold contour (-x).

    The roller target follows the mold surface height; an integral loop adds
    penetration until the measured roller contact force reaches `normal_force`.
    """
    ctx = _ctx(model, ply_name)
    # release: lift the gripper clear
    ctx.held = None
    data.ctrl[ctx.grip_act] = 0.0
    cur = data.site_xpos[ctx.site["gripper_site"]].copy()
    _move(ctx, data, tack_model, "gripper_site", cur + np.array([0.0, 0.0, 0.12]), speed=0.25, min_t=0.2)
    yaw = 0.0  # yaw 0 keeps the arm in its well-conditioned IK branch
    h0 = mold_height(x_start, 0.0)
    dur = abs(x_end - x_start) / speed
    steps = max(1, int(dur / (DT * CTRL_EVERY)))
    for y_lane in y_lanes:
        _move(ctx, data, tack_model, "roller_site",
              np.array([x_start + 0.02, y_lane, h0 + 0.08]), yaw=yaw, speed=0.4, min_t=0.2)
        pen = [0.0]
        ctx.f_int = 0.0

        def follow(p, a, yl=y_lane, pen=pen):
            x = x_start + 0.02 + a * (x_end - x_start - 0.02)
            h = _lookahead_height(x)
            approach = min(1.0, a * 8)  # ease down in the first 1/8 of the stroke
            z = h + 4 * RADIUS + (1 - approach) * 0.04 - pen[0]
            f = _roller_force(ctx, data)
            ctx.log.append((x, z, f, pen[0]))
            pen[0] = float(np.clip(pen[0] + ki * (normal_force - f) * approach, 0.0, 0.01))
            return np.array([x, yl, z])

        for k in range(1, steps + 1):
            a = k / steps
            _tick(ctx, data, tack_model, "roller_site", follow(None, a), yaw)
        _move(ctx, data, tack_model, "roller_site",
              data.site_xpos[ctx.site["roller_site"]] + np.array([0.0, 0.0, 0.08]), speed=0.25, min_t=0.15)
    _settle(ctx, data, tack_model, 0.25)
    return ctx


def mean_gap(model, data, ply_name="ply"):
    """Mean vertex-to-mold gap (m) and per-vertex gaps (nan outside the mold)."""
    ctx = _ctx(model, ply_name)
    v = _vertex_pos(ctx, data)
    gaps = np.full(len(v), np.nan)
    for i, p in enumerate(v):
        h = mold_height(p[0], p[1])
        if h is not None:
            gaps[i] = p[2] - RADIUS - h
    if np.isnan(gaps).all():
        return float("nan"), gaps
    return float(np.nanmean(gaps)), gaps


def corner_bridge_gap(model, data, ply_name="ply"):
    """Max gap of vertices within BRIDGE_ZONE of the mold corner (m); 0 if none."""
    ctx = _ctx(model, ply_name)
    v = _vertex_pos(ctx, data)
    _, gaps = mean_gap(model, data, ply_name)
    near = np.abs(v[:, 0] - CORNER_X) < BRIDGE_ZONE + 0.0
    near &= ~np.isnan(gaps)
    return float(gaps[near].max()) if near.any() else 0.0


def run_single_ply_layup(
    model, data, ply_name, orientation_deg, tack_model, step_cb=None
) -> float:
    """pick -> align -> tack -> sweep; returns the mean vertex-to-mold gap (m)."""
    ctx = _ctx(model, ply_name)
    ctx.step_cb = step_cb
    pick(model, data, ply_name, tack=None)
    align(model, data, orientation_deg, ply_name)
    tack(model, data, tack_model, ply_name)
    sweep(model, data, tack_model, ply_name=ply_name)
    return mean_gap(model, data, ply_name)[0]


def run_multi_ply_layup(
    model, data, ply_names: list[str], orientations_deg: list[float], step_cb=None
) -> list[float]:
    """Lay up multiple plies onto the same mold with active TackModel per ply."""
    gaps = []
    laid = []
    for idx, (ply_name, deg) in enumerate(zip(ply_names, orientations_deg)):
        ctx = _ctx(model, ply_name)
        ctx.step_cb = step_cb
        ctx.prev_tacks = list(laid)
        if idx > 0:
            # Share the initialized arm pose from the previous ply
            prev_ctx = _ctx(model, ply_names[idx - 1])
            ctx.pose = dict(prev_ctx.pose)
            ctx.q_cmd = prev_ctx.q_cmd.copy() if prev_ctx.q_cmd is not None else None
        tack_model = TackModel(ctx.vnum)
        pick(model, data, ply_name, tack=None)
        align(model, data, deg, ply_name)
        tack(model, data, tack_model, ply_name)
        sweep(model, data, tack_model, ply_name=ply_name)
        laid.append((ctx, tack_model))
        gaps.append(mean_gap(model, data, ply_name)[0])
    return gaps
