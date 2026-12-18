# T5: Layup Control Primitives

Implement the four force/impedance-controlled layup *primitives* (`pick`, `align`, `tack`, `sweep`) for one *ply*. See [SPEC.md](../SPEC.md) for control strategy.

## Steps
1. Create `src/control/primitives.py` with:
   - `pick(model, data, ply_name, ...)` — move gripper to feeder table and grasp *ply*.
   - `align(model, data, orientation_deg, ...)` — rotate/position *ply* to target fiber orientation (`0`, `45`, `90`).
   - `tack(model, data, tack_model, ...)` — press leading edge onto mold to activate *tack state*.
   - `sweep(model, data, tack_model, normal_force, ...)` — sweep roller along mold contour with controlled normal force to consolidate and prevent bridging.
   - `run_single_ply_layup(model, data, ply_name, orientation_deg, tack_model) -> float` returning mean vertex-to-mold gap (meters).
2. Create `tests/test_primitives.py` verifying one `0°` *ply* completes `pick -> align -> tack -> sweep` and conforms to the mold (mean vertex–mold gap `< 2 mm`, no corner bridging).

## Reference
- `src/control/primitives.py`
- `src/sim/scene.py`, `src/sim/ply.py`, `src/sim/robot.py`, `src/sim/tack.py`
- `tests/test_primitives.py`

## Done when
- `uv run pytest tests/test_primitives.py` is green (exits 0).

## Scope
Edit only `src/control/primitives.py` and `tests/test_primitives.py`.
