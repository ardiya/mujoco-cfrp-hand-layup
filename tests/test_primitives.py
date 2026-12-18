import numpy as np

from src.control.primitives import (
    build_layup_scene,
    corner_bridge_gap,
    mean_gap,
    run_single_ply_layup,
)
from src.sim.tack import TackModel


def test_single_zero_degree_ply_conforms_to_mold():
    model, data = build_layup_scene("ply", orientation_deg=0.0)
    ctx_n = model.flex_vertnum[0]
    tack_model = TackModel(int(ctx_n))
    gap = run_single_ply_layup(model, data, "ply", 0, tack_model)
    assert np.isfinite(gap)
    assert gap < 2e-3, f"mean gap {gap * 1e3:.2f} mm"
    assert corner_bridge_gap(model, data, "ply") < 5e-3
    assert np.isfinite(mean_gap(model, data, "ply")[0])
