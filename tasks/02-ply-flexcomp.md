# T2: Ply Flexcomp Tuning

Model one prepreg *ply* as a MuJoCo `flexcomp` 2D sheet with high in-plane fiber stiffness, realistic bending compliance, and in-plane shear. See [SPEC.md](../SPEC.md) for physics requirements.

## Steps
1. Create `src/sim/ply.py` with:
   - Tuned stiffness/damping constants documented at the top of the file.
   - `add_ply(spec: mujoco.MjSpec, name: str, size_xy: tuple[float, float] = (0.30, 0.30), grid_n: tuple[int, int] = (10, 10), orientation_deg: float = 0.0, pos: tuple[float, float, float] = (0.0, 0.0, 0.2))` that adds a `flexcomp` sheet to `spec` at `orientation_deg` (`0`, `45`, `90`).
   - Raise solver iterations / lower timestep if needed for stability before lowering stiffness.
2. Create `tests/test_ply.py` verifying:
   - A 300×300 mm *ply* laid over a 1D-curved rod under gravity stays within `< 2%` in-plane strain.
   - The *ply* drapes (vertical sag > 10 mm) without exploding (`NaN` or unbounded velocities).

## Reference
- `src/sim/ply.py`
- `tests/test_ply.py`

## Done when
- `uv run pytest tests/test_ply.py` is green (exits 0).

## Scope
Edit only `src/sim/ply.py` and `tests/test_ply.py`.
