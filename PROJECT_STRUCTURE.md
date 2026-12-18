# Project Structure

```text
mujoco-cfrp-hand-layup/
├── AGENTS.md
├── HANDOVER.md                  # Debugging handover for next session
├── PROJECT_STRUCTURE.md
├── SPEC.md
├── pyproject.toml
├── messages.py                  # MuJoCo Studio shared Event/Snapshot messages
├── sim_plugin.py                # MuJoCo Studio SimPlugin (UR5e + multi-ply layup)
├── viewer_plugin.py             # MuJoCo Studio ViewerPlugin (Dear ImGui controls)
├── launch/
│   └── layup.py                 # Multi-ply CLI entrypoint (headless + MuJoCo Studio)
├── src/
│   ├── control/
│   │   └── primitives.py        # pick, align, tack, sweep & multi-ply primitives
│   └── sim/
│       ├── assets/
│       │   ├── end_effector.xml # Consolidation roller + ply gripper
│       │   ├── mold.xml         # Curved ramp + L-corner mold & feeder table
│       │   └── universal_robots_ur5e/ # Menagerie UR5e MJCF & OBJ meshes
│       ├── ply.py               # Flexcomp CFRP ply model & orientation
│       ├── robot.py             # Menagerie UR5e arm attachment & damped-LS IK
│       ├── scene.py             # Base MuJoCo scene builder
│       └── tack.py              # Pressure-activated, peelable resin tack model
├── tasks/                       # Worker task briefs (01-06)
└── tests/
    ├── test_ply.py
    ├── test_primitives.py
    ├── test_robot.py
    ├── test_scene.py
    └── test_tack.py
```
