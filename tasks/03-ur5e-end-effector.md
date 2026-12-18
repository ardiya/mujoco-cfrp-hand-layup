# T3: UR5e Robot and End-Effector

Attach a Universal Robots UR5e arm and a dual-purpose consolidation roller + ply gripper end-effector to the scene. See [SPEC.md](../SPEC.md) for robot/end-effector requirements.

## Steps
1. Create `src/sim/assets/end_effector.xml` defining a compact dual-purpose end-effector:
   - A cylindrical consolidation roller (`roller` geom, free-spinning or low-friction) with a force/touch sensor site.
   - A ply gripper (pinch/vacuum pad or two-fingered clamp) for picking a *ply*.
2. Create `src/sim/robot.py` with:
   - `attach_ur5e(spec: mujoco.MjSpec, base_pos: tuple[float, float, float] = (-0.5, 0.0, 0.0))` that builds/attaches a 6-DOF UR5e kinematic chain (with position/motor actuators) and attaches `end_effector.xml` to the wrist flange.
   - `solve_ik(model: mujoco.MjModel, data: mujoco.MjData, target_pos: np.ndarray, site_name: str = "roller_site", max_iters: int = 100) -> np.ndarray` using damped least-squares Jacobian IK.
3. Create `tests/test_robot.py` verifying UR5e + end-effector compile in the scene and `solve_ik` reaches 3 distinct points on the mold within `< 5 mm`.

## Reference
- `src/sim/assets/end_effector.xml`
- `src/sim/robot.py`
- `src/sim/scene.py` (from T1)
- `tests/test_robot.py`

## Done when
- `uv run pytest tests/test_robot.py` is green (exits 0).

## Scope
Edit only `src/sim/assets/end_effector.xml`, `src/sim/robot.py`, and `tests/test_robot.py`.
