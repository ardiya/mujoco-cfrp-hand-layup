import mujoco
from src.sim.scene import build_base_spec, compile_scene


def test_build_base_spec():
    spec = build_base_spec()
    assert isinstance(spec, mujoco.MjSpec)


def test_scene_compiles_and_bodies_exist():
    model, data = compile_scene()
    assert isinstance(model, mujoco.MjModel)
    assert isinstance(data, mujoco.MjData)

    mold_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mold")
    table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "feeder_table")
    assert mold_id >= 0
    assert table_id >= 0

    # Verify implicitfast integrator
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Step simulation to confirm stability
    for _ in range(10):
        mujoco.mj_step(model, data)


def test_mold_has_curve_and_l_corner():
    model, _ = compile_scene()
    mold_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mold")

    geom_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        for i in range(model.ngeom)
        if model.geom_bodyid[i] == mold_id
    ]

    curve_geoms = [name for name in geom_names if name and "curve" in name]
    assert len(curve_geoms) >= 3

    assert "mold_l_horiz" in geom_names
    assert "mold_l_vert" in geom_names
