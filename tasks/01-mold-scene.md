# T1: Mold and Scene

Build the base MuJoCo scene with a single-curvature + L-corner mold and a ply feeder table. See [SPEC.md](../SPEC.md) for overall v1 scope.

## Steps
1. Create `src/sim/assets/mold.xml` defining:
   - A rigid mold body (`mold`) with a curved ramp transitioning into an L-corner (composite of smooth/angled collision geoms or mesh/capsule-approximated curve + corner).
   - A flat feeder table (`feeder_table`) positioned within reach of the mold.
   - Standard lighting, floor, and `implicitfast` integrator defaults.
2. Create `src/sim/scene.py` with:
   - `build_base_spec() -> mujoco.MjSpec` that loads `mold.xml`.
   - `compile_scene() -> tuple[mujoco.MjModel, mujoco.MjData]`.
3. Create `tests/test_scene.py` verifying the scene compiles, `mold` and `feeder_table` bodies exist, and the mold has both curved/angled surface geoms and an L-corner.

## Reference
- `src/sim/assets/mold.xml`
- `src/sim/scene.py`
- `tests/test_scene.py`

## Done when
- `uv run pytest tests/test_scene.py` is green (exits 0).

## Scope
Edit only `src/sim/assets/mold.xml`, `src/sim/scene.py`, and `tests/test_scene.py`.
