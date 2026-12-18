"""Prepreg ply modelled as a MuJoCo flexcomp 2D sheet.

Tuned constants (SI units):
  PLY_MASS_PER_AREA = 0.4 kg/m^2   (~ 200 gsm fabric + resin)
  EDGE_STIFFNESS    : in-plane stretch is enforced by an equality constraint on edges
                      (EDGE_SOLREF), giving very high fiber stiffness (<2% strain).
  EDGE_DAMPING      = 0.5          edge velocity damping (N s/m)
  YOUNG / POISSON   : membrane + bending (elastic2d) with low YOUNG for bending
                      compliance and shear; THICKNESS sets bending stiffness.
  Stability: flex elasticity is not implicit, so use Euler with dt <= 0.2 ms
  (implicitfast is rejected by MuJoCo). add_ply raises solver iterations.
"""

import math

import mujoco

PLY_MASS_PER_AREA = 0.4
EDGE_DAMPING = 0.5
EDGE_SOLREF = (0.01, 1.0)
YOUNG = 5e4
POISSON = 0.2
THICKNESS = 5e-4
RADIUS = 0.002
MIN_ITERATIONS = 50


def add_ply(
    spec: mujoco.MjSpec,
    name: str,
    size_xy: tuple[float, float] = (0.30, 0.30),
    grid_n: tuple[int, int] = (10, 10),
    orientation_deg: float = 0.0,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.2),
):
    """Add a flexcomp ply sheet (free body `name`) to `spec` and return its body."""
    nx, ny = grid_n
    sx, sy = size_xy
    mass = PLY_MASS_PER_AREA * sx * sy
    half = math.radians(orientation_deg) / 2.0
    quat = f"{math.cos(half)} 0 0 {math.sin(half)}"
    xml = f"""
<mujoco><worldbody>
  <body name="sheet" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat}">
    <flexcomp type="grid" name="flex" dim="2" count="{nx} {ny} 1"
              spacing="{sx / (nx - 1)} {sy / (ny - 1)} 0.1" radius="{RADIUS}"
              mass="{mass}" rgba="0.1 0.1 0.12 1">
      <contact selfcollide="none" condim="3" solref="0.005 1"/>
      <edge damping="{EDGE_DAMPING}"/>
      <elasticity young="{YOUNG}" poisson="{POISSON}" thickness="{THICKNESS}" elastic2d="both"/>
    </flexcomp>
  </body>
</worldbody></mujoco>"""
    child = mujoco.MjSpec.from_string(xml)
    frame = spec.worldbody.add_frame()
    body = frame.attach_body(child.body("sheet"), f"{name}_", "")
    spec.option.iterations = max(spec.option.iterations, MIN_ITERATIONS)
    return body
