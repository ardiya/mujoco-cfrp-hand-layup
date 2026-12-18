"""Multi-ply CFRP layup launch script with headless and MuJoCo Studio modes."""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import mujoco

from src.control.primitives import build_multi_ply_scene, run_multi_ply_layup


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-ply CFRP hand-layup simulation.")
    parser.add_argument(
        "--plies",
        type=str,
        default="0,45,90",
        help="Comma-separated ply fiber orientations in degrees (e.g. 0,45,90).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI, print final gap per ply, and exit.",
    )
    return parser.parse_args(argv)


def _launch_viewer(model: mujoco.MjModel, data: mujoco.MjData):
    try:
        import mujoco.studio
        return mujoco.studio.launch_passive(model, data)
    except Exception:
        import mujoco.viewer
        return mujoco.viewer.launch_passive(model, data)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    orientations = [float(x.strip()) for x in args.plies.split(",") if x.strip()]
    model, data, ply_names = build_multi_ply_scene(orientations)

    if args.headless:
        gaps = run_multi_ply_layup(model, data, ply_names, orientations)
        for idx, (deg, gap_m) in enumerate(zip(orientations, gaps)):
            print(f"Ply {idx + 1} ({deg:.0f} deg): final mean gap = {gap_m * 1000.0:.2f} mm")
    else:
        with _launch_viewer(model, data) as viewer:
            tick_count = [0]

            def on_step():
                tick_count[0] += 1
                if tick_count[0] % 5 == 0 and viewer.is_running():
                    viewer.sync()

            gaps = run_multi_ply_layup(model, data, ply_names, orientations, step_cb=on_step)
            for idx, (deg, gap_m) in enumerate(zip(orientations, gaps)):
                print(f"Ply {idx + 1} ({deg:.0f} deg): final mean gap = {gap_m * 1000.0:.2f} mm")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()

    return 0


if __name__ == "__main__":
    sys.exit(main())
