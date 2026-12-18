"""Pressure-activated, peelable resin tack between a ply and a surface.

Per-vertex tack state in [0, 1]:
  - light contact          -> baseline_tack
  - normal force >= f_consolidate -> tack rises toward 1 at consolidate_rate (1/s)
  - pull (negative normal force) > f_breakaway -> detached, tack = 0
Adhesion is a spring-damper pulling each tacked vertex toward its anchor point,
scaled by tack, applied through data.xfrc_applied.
"""

import mujoco
import numpy as np


class TackModel:
    def __init__(self, n, baseline_tack=0.1, f_consolidate=2.0, f_breakaway=5.0,
                 consolidate_rate=2.0, stiffness=200.0, damping=2.0):
        self.baseline_tack = baseline_tack
        self.f_consolidate = f_consolidate
        self.f_breakaway = f_breakaway
        self.consolidate_rate = consolidate_rate
        self.stiffness = stiffness
        self.damping = damping
        self.tack = np.zeros(n)
        self.anchor = np.zeros((n, 3))
        self.attached = np.zeros(n, bool)

    def update(self, normal_force, contact, pos, dt):
        """normal_force>0 presses into surface, <0 pulls away. contact: bool per vertex."""
        f = np.asarray(normal_force, float)
        contact = np.asarray(contact, bool)
        pos = np.asarray(pos, float)
        detach = self.attached & (-f > self.f_breakaway)
        self.tack[detach] = 0.0
        self.attached[detach] = False
        touch = contact & ~detach
        new = touch & ~self.attached
        self.anchor[new] = pos[new]
        self.attached[new] = True
        self.tack[new] = np.maximum(self.tack[new], self.baseline_tack)
        press = touch & (f >= self.f_consolidate)
        self.tack[press] = np.minimum(1.0, self.tack[press] + self.consolidate_rate * dt)
        return detach

    def forces(self, pos, vel):
        """Spring-damper adhesion force per vertex (zero where detached)."""
        f = -self.stiffness * (pos - self.anchor) - self.damping * vel
        return f * (self.tack * self.attached)[:, None]


def _flex_vertex_bodies(model, flex_id):
    adr, num = model.flex_vertadr[flex_id], model.flex_vertnum[flex_id]
    return np.array(model.flex_vertbodyid[adr:adr + num])


def step_tack(model, data, tack, flex_id=0):
    """Estimate per-vertex normal force from contacts, update tack, apply adhesion."""
    bodies = _flex_vertex_bodies(model, flex_id)
    pos = data.xpos[bodies].copy()
    vel = np.array([data.cvel[b][3:] for b in bodies])
    n = len(bodies)
    normal = np.zeros(n)
    contact = np.zeros(n, bool)
    idx = {b: i for i, b in enumerate(bodies)}
    buf = np.zeros(6)
    for ci in range(data.ncon):
        c = data.contact[ci]
        for g in c.geom:
            b = model.geom_bodyid[g]
            if b in idx:
                mujoco.mj_contactForce(model, data, ci, buf)
                normal[idx[b]] += buf[0]
                contact[idx[b]] = True
    # pull on an attached vertex: adhesion spring stretched away along +z
    z_pull = tack.stiffness * np.maximum(pos[:, 2] - tack.anchor[:, 2], 0) * tack.tack
    normal = np.where(tack.attached, normal - z_pull, normal)
    contact |= tack.attached
    tack.update(normal, contact, pos, model.opt.timestep)
    data.xfrc_applied[bodies, :3] = tack.forces(pos, vel)
    return tack
