# Debugging Handover — CFRP Hand Layup

Use `uv run` for all commands (`mujoco==4.2.0`, `mujoco-studio-wasm==4.2.0`, `pytest==9.2.0`).

## Quick Commands
- Fast unit tests (scene, ply, robot, tack): `uv run pytest tests/test_scene.py tests/test_ply.py tests/test_robot.py tests/test_tack.py -q`
- Full suite (~3.5 min): `uv run pytest -q`
- Headless multi-ply run: `uv run python launch/layup.py --plies 0,45,90 --headless`
- Interactive MuJoCo Studio (`mujoco.studio`): `uv run python launch/layup.py --plies 0,45,90`

## Architecture Map
| Layer | Files | Purpose |
|---|---|---|
| Scene & Mold | `src/sim/scene.py`, `src/sim/assets/mold.xml` | Curved ramp + L-corner mold, feeder table |
| Ply | `src/sim/ply.py` | 2D `flexcomp` sheet, stiffness/damping, `add_ply()` |
| Robot | `src/sim/robot.py`, `src/sim/assets/universal_robots_ur5e/`, `src/sim/assets/end_effector.xml` | Menagerie UR5e 6-DOF arm + roller/gripper + `solve_ik()` |
| Tack | `src/sim/tack.py` | `TackModel` (baseline, pressure-activated, peel breakaway) |
| Control | `src/control/primitives.py` | `pick`, `align`, `tack`, `sweep`, `run_single_ply_layup()`, `run_multi_ply_layup()` |
| CLI | `launch/layup.py` | Multi-ply runner + live `mujoco.studio` / viewer sync |
| Studio Sidecar | `messages.py`, `sim_plugin.py`, `viewer_plugin.py` | Live `studiod` hot-reloading SimPlugin & Dear ImGui ViewerPlugin |

## Resolved in This Session
1. **Replaced capsule arm with Menagerie UR5e**: Integrated `universal_robots_ur5e` meshes/MJCF in `src/sim/robot.py` with `ur5e_` / `ee_` prefixes and updated `SEED_Q`.
2. **Fixed negative ply-to-mold gap**: Updated `_mold_profile()` in `src/control/primitives.py` to stop before `mold_l_vert` (`x < CORNER_X`), preventing downward raycasts from hitting the top of the vertical L-corner wall.
3. **Fixed multi-ply stacking & ply-to-ply tack**: Added `build_multi_ply_scene()` and `run_multi_ply_layup()` in `src/control/primitives.py`, updated `_step_tack()` for ply-to-ply contacts, and kept previously laid plies' adhesion active.
4. **Fixed live visualization & Studio integration**: Fixed `import mujoco.studio` and live `step_cb` syncing in `launch/layup.py`, and added `messages.py`, `sim_plugin.py`, `viewer_plugin.py` for `studiod`.
5. **Fixed rigid-plank flying ply**: Updated `pick()`/`tack()`/`sweep()` in `src/control/primitives.py` and `sim_plugin.py` to hold only the leading-edge jaw strip (`edge_x - 1.2 * pitch`) so the sheet drapes under gravity, with 3-lane roller consolidation (`y = 0, -0.07, +0.07`).
6. **Eliminated empty-prefix warnings & arena OOM**: Added non-empty prefixes in `ply.py`/`robot.py` and set `spec.memory = 128 * 1024 * 1024` for multi-ply contact scenes.

## Next Steps / Known Considerations
- **Multi-ply `45°`/`90°` verification**: Run `uv run python launch/layup.py --plies 0,45,90 --headless` and inspect per-ply mean gaps and `corner_bridge_gap` when stacking angled plies.
- **Studio `sim_plugin.py` vs `primitives.py`**: `_StepLayupController` in `sim_plugin.py` mirrors `src/control/primitives.py` as a step-driven state machine; keep both in sync or unify them into a shared generator.
- **Future milestones (`SPEC.md`)**: Multi-robot collaborative handling, honeycomb core placement, and double-curvature aerodynamic wing molds.
