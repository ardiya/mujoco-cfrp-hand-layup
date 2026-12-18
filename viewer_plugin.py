"""Viewer-side Dear ImGui MuJoCo Studio plugin for CFRP hand layup."""

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
    """CFRP Hand Layup controls and live ply telemetry."""

    plies_csv: str = "0,45,90"
    normal_force: float = 3.0
    telemetry: user_messages.LayupTelemetry = user_messages.LayupTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.LayupTelemetry) -> None:
        self.telemetry = snapshot

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "CFRP Hand Layup###CfrpLayupWindow", self.window_open
        )
        try:
            if not expanded:
                return
            t = self.telemetry
            imgui.TextUnformatted(f"Phase: {t.phase}")
            imgui.TextUnformatted(f"Ply: {t.current_ply} / {t.total_plies}")
            imgui.TextUnformatted(f"Sim time: {t.sim_time:.2f} s")
            if t.mean_gap_mm is not None:
                imgui.TextUnformatted(f"Mean gap: {t.mean_gap_mm:.2f} mm")
            imgui.Separator()

            changed, new_plies = imgui.InputText("Plies (deg)", self.plies_csv, 64)
            if changed:
                self.plies_csv = new_plies
            nf_changed, new_nf = imgui.SliderFloat(
                "Roller Force (N)", self.normal_force, 0.5, 10.0, "%.1f"
            )
            if nf_changed:
                self.normal_force = new_nf

            if imgui.Button("Apply & Restart"):
                self.viewer.send_to_sim(
                    user_messages.SceneConfig(
                        plies_csv=self.plies_csv,
                        normal_force=self.normal_force,
                    )
                )
            imgui.SameLine()
            if imgui.Button("Reset Layup"):
                self.viewer.send_to_sim(user_messages.StartLayupEvent())
        finally:
            imgui.End()
