from pathlib import Path
import mujoco


MOLD_XML_PATH = Path(__file__).resolve().parent / "assets" / "mold.xml"


def build_base_spec() -> mujoco.MjSpec:
    """Load the base mold and feeder table MJCF into an MjSpec."""
    return mujoco.MjSpec.from_file(str(MOLD_XML_PATH))


def compile_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the base scene into a MuJoCo MjModel and MjData."""
    spec = build_base_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
