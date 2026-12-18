# T6: Multi-Ply Launch and Studio Integration

Create the CLI entrypoint for multi-ply layup (`0° / 45° / 90°`) with headless verification and MuJoCo Studio visualization.

## Steps
1. Create `launch/layup.py` accepting `--plies 0,45,90` and `--headless` (flag).
2. Build the scene, attach UR5e + end-effector, spawn each *ply* at its target orientation, and run `pick -> align -> tack -> sweep` sequentially with `TackModel`.
3. In `--headless` mode: run the full sequence, print the final mean vertex–mold gap (in mm) per *ply*, and exit `0`.
4. Without `--headless`: launch MuJoCo Studio (`mujoco_studio.launch_passive` or `mujoco.viewer.launch_passive` fallback) stepping the layup live.

## Reference
- `launch/layup.py`
- `src/sim/scene.py`, `src/sim/ply.py`, `src/sim/robot.py`, `src/sim/tack.py`
- `src/control/primitives.py`

## Done when
- `uv run python launch/layup.py --plies 0,45,90 --headless` exits `0` and prints the final gap per *ply*.

## Scope
Edit only `launch/layup.py`.
