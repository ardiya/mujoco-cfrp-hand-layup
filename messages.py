"""Shared message definitions between sim_plugin.py and viewer_plugin.py."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
    """UI -> sim: layup parameters."""

    plies_csv: str = "0,45,90"
    normal_force: float = 3.0


@dataclasses.dataclass(frozen=True)
class StartLayupEvent(messages.Event):
    """UI -> sim: start or restart the automated layup sequence."""


@dataclasses.dataclass(frozen=True)
class LayupTelemetry(messages.Snapshot):
    """sim -> UI: latest-wins summary of the layup progress."""

    sim_time: float = 0.0
    phase: str = "idle"
    current_ply: int = 0
    total_plies: int = 0
    mean_gap_mm: float | None = None
