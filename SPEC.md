# CFRP Hand Layup Simulation Specification

## 1. Objective
Simulate automated multi-ply layup of resin-impregnated carbon fiber reinforced polymer (CFRP) broadgoods (prepreg sheets) with realistic fabric deformation and pressure-activated resin tackiness.

## 2. Scope (v1)
- **Process**: Multi-ply stacking of pre-cut woven prepreg sheets at target fiber orientations (`0°`, `45°`, `90°`).
- **Mold Geometry**: Single-curvature mold (e.g., L-bracket, C-channel, or curved ramp) to validate bending, corner consolidation, and bridging behavior.
- **Robot & End-Effector**: Single 6/7-DOF industrial/cobot arm (e.g., UR5e or Franka FR3) with a dual-purpose consolidation roller + ply gripper (or tool-changer).
- **Control Strategy**: Force/impedance-controlled layup primitives:
  1. Pick prepreg ply from feeder/table.
  2. Align to target fiber orientation (`0° / 45° / 90°`).
  3. Tack leading edge onto the mold (or previous ply).
  4. Sweep roller along the mold contour with controlled normal force to consolidate and prevent bridging/air pockets.
  5. Repeat for subsequent plies.

## 3. Physics Requirements
- **Fabric Mechanics**: Deformable 2D sheet (`flexcomp` shell/grid in MuJoCo) tuned for high in-plane fiber stiffness (warp/weft), realistic bending compliance, and in-plane shear.
- **Resin Tackiness (Pressure-Activated & Peelable)**:
  - Light contact produces low baseline tack.
  - Consolidation pressure (roller normal force) increases adhesion state between ply-to-mold and ply-to-ply.
  - Pulling above a peel/shear breakaway threshold detaches the ply, enabling realistic springback, bridging, and peel behavior.

## 4. Software Architecture
- **Runtime (v1)**: Pure Python + MuJoCo (with MuJoCo Studio for interactive visualization).
- **Hardware / ROS 2 Readiness**: Clean separation between simulation physics (`src/sim/`), robot control primitives (`src/control/`), and launch entrypoints (`launch/`) so a ROS 2 or physical robot driver bridge can be added later without refactoring core logic.

## 5. Future Milestones
- Multi-robot collaborative handling for large/wide prepreg sheets.
- Honeycomb core placement (sandwich structures).
- Double-curvature aerodynamic molds (e.g., wing skins / automotive fairings) with wrinkle detection and avoidance.
