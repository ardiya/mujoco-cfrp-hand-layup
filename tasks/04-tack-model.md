# T4: Pressure-Activated Tack Model

Implement pressure-activated, peelable resin *tack state* between a *ply* and the mold (or previous *ply*). See [SPEC.md](../SPEC.md) for tackiness requirements.

## Steps
1. Create `src/sim/tack.py` with:
   - `TackModel` class tracking per-vertex *tack state* in `[0.0, 1.0]`.
   - Light contact produces low baseline adhesion (`baseline_tack`).
   - Consolidation normal force `>= f_consolidate` over time increases *tack state* toward `1.0`.
   - Pulling above `f_breakaway` detaches the vertex (resets *tack state* to `0.0`), enabling springback/peel.
   - Apply adhesion forces in `step_tack(model, data)` (via MuJoCo `xfrc_applied` spring-damper or equality/weld constraints).
2. Create `tests/test_tack.py` verifying all three regimes:
   - Light contact gives baseline adhesion.
   - Pressing at `>= f_consolidate` raises *tack state*.
   - Pulling above `f_breakaway` detaches the *ply*.

## Reference
- `src/sim/tack.py`
- `src/sim/ply.py` (from T2)
- `tests/test_tack.py`

## Done when
- `uv run pytest tests/test_tack.py` is green (exits 0).

## Scope
Edit only `src/sim/tack.py` and `tests/test_tack.py`.
