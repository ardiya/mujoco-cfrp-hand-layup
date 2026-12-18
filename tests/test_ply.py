import mujoco
import numpy as np

from src.sim.ply import add_ply


def _build(orientation=0.0):
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.0002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    # Rod along y, curved ply drapes over it (axis along y, top at z=0.2)
    rod = spec.worldbody.add_body(name="rod", pos=[0, 0, 0.1])
    g = rod.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = [0.1, 0.25, 0]
    g.quat = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]
    add_ply(spec, "ply", orientation_deg=orientation, pos=(0, 0, 0.25))
    return spec.compile()


def test_ply_drapes_with_low_strain():
    model = _build()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    adr, n = model.flex_vertadr[0], model.flex_vertnum[0]
    edges = model.flex_edge.reshape(-1, 2)
    rest = data.flexvert_xpos[adr : adr + n].copy()
    l0 = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    z0 = rest[:, 2].mean()
    max_v = 0.0
    for _ in range(10000):
        mujoco.mj_step(model, data)
        max_v = max(max_v, np.abs(data.qvel).max())
    assert np.isfinite(data.qpos).all() and max_v < 50.0
    x = data.flexvert_xpos[adr : adr + n]
    l = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    strain = np.abs(l / l0 - 1).max()
    assert strain < 0.02, strain
    assert z0 - x[:, 2].min() > 0.01
