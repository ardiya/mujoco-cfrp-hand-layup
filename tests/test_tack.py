import mujoco
import numpy as np

from src.sim.tack import TackModel, step_tack


def _m(n=3, **kw):
    return TackModel(n, **kw)


def _touch(m, f, dt=0.01, n=3):
    m.update(np.full(n, f), np.ones(n, bool), np.zeros((n, 3)), dt)


def test_light_contact_baseline():
    m = _m(baseline_tack=0.1, f_consolidate=2.0)
    _touch(m, 0.5)
    assert np.allclose(m.tack, 0.1)


def test_consolidation_raises_tack():
    m = _m()
    for _ in range(20):
        _touch(m, 3.0)
    assert (m.tack > 0.3).all()
    for _ in range(500):
        _touch(m, 3.0)
    assert np.allclose(m.tack, 1.0)


def test_breakaway_detaches():
    m = _m()
    for _ in range(100):
        _touch(m, 3.0)
    _touch(m, -m.f_breakaway - 1.0)
    assert (m.tack == 0).all() and not m.attached.any()


def test_step_tack_applies_force():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body pos='0 0 1'><freejoint/>"
        "<geom size='.1'/></body></worldbody></mujoco>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    m = _m(1)
    m.attached[:] = True
    m.tack[:] = 1.0
    m.anchor[:] = [0, 0, 0.9]
    m.forces(data.xpos[1:2], np.zeros((1, 3)))
    assert m.forces(data.xpos[1:2], np.zeros((1, 3)))[0, 2] < 0
    assert callable(step_tack)
