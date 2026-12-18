"""Simulation-side MuJoCo Studio plugin for CFRP multi-ply hand layup."""

import math
import pathlib

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

from src.control import primitives as prim
from src.sim.ply import RADIUS, add_ply
from src.sim.robot import END_EFFECTOR_XML_PATH, UR5E_XML_PATH, attach_ur5e
from src.sim.scene import MOLD_XML_PATH, build_base_spec
from src.sim.tack import TackModel


class _StepLayupController:
    """Drives multi-ply layup one physics step at a time inside Studio's loop."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, ply_names: list[str],
                 orientations: list[float], normal_force: float = 3.0):
        self.model = model
        self.data = data
        self.ply_names = ply_names
        self.orientations = orientations
        self.normal_force = normal_force
        self.ply_idx = 0
        self.phase = "init"
        self.laid: list[tuple[prim._Ctx, TackModel]] = []
        self.tack_model: TackModel | None = None
        self.ctx: prim._Ctx | None = None
        self.step_k = 0
        self.queue: list[tuple] = []
        self._init_scene()

    def _init_scene(self) -> None:
        self.ctx = prim._Ctx(self.model, self.ply_names[0])
        self.data.qpos[self.ctx.arm_q] = prim.SEED_Q
        self.data.ctrl[self.ctx.arm_act] = prim.SEED_Q
        mujoco.mj_forward(self.model, self.data)
        self.ctx.pose = {
            "pos": self.data.site_xpos[self.ctx.site["gripper_site"]].copy(),
            "yaw": 0.0,
        }
        self._enqueue_ply(0)

    def _enqueue_ply(self, idx: int) -> None:
        self.ply_idx = idx
        ply_name = self.ply_names[idx]
        deg = self.orientations[idx]
        prev_pose = dict(self.ctx.pose) if self.ctx is not None else {"pos": None, "yaw": 0.0}
        prev_q = self.ctx.q_cmd.copy() if self.ctx is not None and self.ctx.q_cmd is not None else None
        self.ctx = prim._Ctx(self.model, ply_name)
        self.ctx.pose = prev_pose
        self.ctx.q_cmd = prev_q
        self.tack_model = TackModel(self.ctx.vnum)
        self.phase = f"ply {idx + 1} ({deg:.0f} deg)"
        self.queue = [
            ("init_arm",) if idx == 0 else ("noop",),
            ("move", "gripper_site", np.array([-0.35, 0.0, 0.35]), 0.0, 0.4, 0.25),
            ("pick_approach", deg),
        ]

    def step(self) -> None:
        if self.phase == "done":
            for prev_ctx, prev_tack in self.laid:
                prim._apply_adhesion(prev_ctx, self.data, prev_tack)
            return

        # Apply tack & adhesion for current and previously laid plies
        if self.tack_model is not None and self.step_k % prim.TACK_EVERY == 0:
            prim._step_tack(self.ctx, self.data, self.tack_model, prim.TACK_EVERY * prim.DT)
        if self.tack_model is not None:
            prim._apply_adhesion(self.ctx, self.data, self.tack_model)
        for prev_ctx, prev_tack in self.laid:
            prim._apply_adhesion(prev_ctx, self.data, prev_tack)
        prim._apply_hold(self.ctx, self.data)

        if self.step_k % prim.CTRL_EVERY == 0:
            self._control_tick()
        self.step_k += 1

    def _control_tick(self) -> None:
        if not self.queue:
            self.laid.append((self.ctx, self.tack_model))
            if self.ply_idx + 1 < len(self.ply_names):
                self._enqueue_ply(self.ply_idx + 1)
            else:
                self.phase = "done"
            return

        task = self.queue[0]
        kind = task[0]
        if kind == "noop":
            self.queue.pop(0)
        elif kind == "init_arm":
            target = np.array([-0.40, 0.0, 0.35])
            self._ik_cmd("gripper_site", target, 0.0)
            if len(task) == 1:
                self.queue[0] = ("init_arm", 1)
            elif task[1] >= 150 or np.linalg.norm(self.data.site_xpos[self.ctx.site["gripper_site"]] - target) < 3e-3:
                self.queue.pop(0)
            else:
                self.queue[0] = ("init_arm", task[1] + 1)
        elif kind == "pick_approach":
            deg = task[1]
            self.queue.pop(0)
            v = prim._vertex_pos(self.ctx, self.data)
            edge_x = v[:, 0].max()
            pitch = np.ptp(v[:, 0]) / (math.isqrt(self.ctx.vnum) - 1)
            strip = np.where(v[:, 0] > edge_x - 1.2 * pitch)[0]
            grasp = np.array([edge_x, v[strip, 1].mean(), v[:, 2].max()])
            above = grasp + np.array([0.0, 0.0, prim.HOVER])
            self.ctx.strip = strip
            h = prim.mold_height(0.09, 0.0)
            self.queue = [
                ("move", "gripper_site", above, 0.0, 0.4, 0.25),
                ("move", "gripper_site", grasp + np.array([0.0, 0.0, prim.GRASP_OFFSET]), 0.0, 0.15, 0.25),
                ("grasp_all",),
                ("settle", 0.05),
                ("move", "gripper_site", above + np.array([0.0, 0.0, 0.22]), 0.0, 0.25, 0.25),
                ("move_yaw", math.radians(deg), 0.4),
                ("move", "gripper_site", np.array([-0.30, 0.0, h + 0.34]), None, 0.35, 0.25),
                ("tack_sequence", deg),
            ] + self.queue
        elif kind == "grasp_all":
            self.queue.pop(0)
            v = prim._vertex_pos(self.ctx, self.data)
            c, r = prim._grip_frame(self.ctx, self.data)
            strip = self.ctx.strip
            self.ctx.held = (strip, (v[strip] - c) @ r)
        elif kind == "tack_sequence":
            self.queue.pop(0)
            ex, ey = 0.09, 0.0
            h = prim.mold_height(ex, ey)
            ply_t = RADIUS * 2
            v = prim._vertex_pos(self.ctx, self.data)
            strip_z = v[self.ctx.strip, 2].mean()
            offs = self.data.site_xpos[self.ctx.site["gripper_site"]][2] - strip_z
            hold_z = h + 0.06 + offs
            self.queue = [
                ("move", "gripper_site", np.array([-0.20, 0.0, h + 0.28 + offs]), None, 0.35, 0.25),
                ("move", "gripper_site", np.array([ex, ey, hold_z]), None, 0.20, 0.25),
                ("settle", 0.35),
                ("move", "gripper_site", np.array([ex, ey, h + ply_t + offs - 0.002]), None, 0.06, 0.25),
                ("settle", 0.40),
                ("release",),
                ("sweep_init",),
            ] + self.queue
        elif kind == "hold_strip":
            self.queue.pop(0)
            c, r = prim._grip_frame(self.ctx, self.data)
            vv = prim._vertex_pos(self.ctx, self.data)
            self.ctx.held = (self.ctx.strip, (vv[self.ctx.strip] - c) @ r)
        elif kind == "release":
            self.queue.pop(0)
            self.ctx.held = None
            cur = self.data.site_xpos[self.ctx.site["gripper_site"]].copy()
            self.queue = [
                ("move", "gripper_site", cur + np.array([0.0, 0.0, 0.12]), None, 0.2, 0.25),
            ] + self.queue
        elif kind == "sweep_init":
            self.queue.pop(0)
            x_start, x_end, speed = 0.06, -0.22, 0.16
            h0 = prim.mold_height(x_start, 0.0)
            steps = max(1, int((abs(x_end - x_start) / speed) / (prim.DT * prim.CTRL_EVERY)))
            lanes = []
            for yl in (0.0, -0.07, 0.07):
                lanes.extend([
                    ("move", "roller_site", np.array([x_start + 0.02, yl, h0 + 0.08]), 0.0, 0.4, 0.2),
                    ("sweep_step", 1, steps, x_start, x_end, 0.0, yl),
                    ("lift_roller",),
                ])
            lanes.append(("settle", 0.25))
            self.queue = lanes + self.queue
        elif kind == "sweep_step":
            _, k, steps, x_start, x_end, pen, yl = task
            a = k / steps
            x = x_start + 0.02 + a * (x_end - x_start - 0.02)
            h = prim._lookahead_height(x)
            approach = min(1.0, a * 8)
            z = h + 4 * RADIUS + (1 - approach) * 0.04 - pen
            f = prim._roller_force(self.ctx, self.data)
            pen = float(np.clip(pen + 2e-5 * (self.normal_force - f) * approach, 0.0, 0.01))
            self._ik_cmd("roller_site", np.array([x, yl, z]), 0.0)
            if k >= steps:
                self.queue.pop(0)
            else:
                self.queue[0] = ("sweep_step", k + 1, steps, x_start, x_end, pen, yl)
        elif kind == "lift_roller":
            self.queue.pop(0)
            cur = self.data.site_xpos[self.ctx.site["roller_site"]].copy()
            self.queue = [("move", "roller_site", cur + np.array([0.0, 0.0, 0.08]), 0.0, 0.2, 0.2)] + self.queue
        elif kind == "settle":
            rem = task[1] - prim.DT * prim.CTRL_EVERY
            if rem <= 0:
                self.queue.pop(0)
            else:
                self.queue[0] = ("settle", rem)
        elif kind == "move_yaw":
            _, y1, min_t = task[:3]
            if len(task) == 3:
                pos = self.ctx.pose["pos"].copy()
                y0 = self.ctx.pose["yaw"]
                steps = max(1, int(max(min_t, abs(y1 - y0)) / (prim.DT * prim.CTRL_EVERY)))
                self.queue[0] = ("move_yaw", y1, min_t, 1, steps, pos, y0)
                return
            _, y1, min_t, k, steps, pos, y0 = task
            a = k / steps
            a = a * a * (3 - 2 * a)
            self._ik_cmd("gripper_site", pos, y0 + a * (y1 - y0))
            if k >= steps:
                self.queue.pop(0)
            else:
                self.queue[0] = ("move_yaw", y1, min_t, k + 1, steps, pos, y0)
        elif kind == "move":
            _, site, target, yaw, speed, min_t = task[:6]
            if len(task) == 6:
                start = self.data.site_xpos[self.ctx.site[site]].copy()
                y0 = self.ctx.pose["yaw"]
                y1 = y0 if yaw is None else yaw
                dur = max(min_t, np.linalg.norm(target - start) / speed, abs(y1 - y0))
                steps = max(1, int(dur / (prim.DT * prim.CTRL_EVERY)))
                self.queue[0] = ("move", site, target, yaw, speed, min_t, 1, steps, start, y0, y1)
                return
            _, site, target, yaw, speed, min_t, k, steps, start, y0, y1 = task
            a = k / steps
            a = a * a * (3 - 2 * a)
            self._ik_cmd(site, start + a * (target - start), y0 + a * (y1 - y0))
            if k >= steps:
                self.queue.pop(0)
            else:
                self.queue[0] = ("move", site, target, yaw, speed, min_t, k + 1, steps, start, y0, y1)

    def _ik_cmd(self, site: str, pos: np.ndarray, yaw: float) -> None:
        self.ctx.pose = {"pos": np.asarray(pos, float), "yaw": yaw}
        self.ctx.q_cmd = prim._ik(self.ctx, self.data, site, self.ctx.pose["pos"], yaw)
        self.data.ctrl[self.ctx.arm_act] = self.ctx.q_cmd


class SimPlugin(plugin.SimPlugin):
    """Builds the CFRP layup scene and drives the UR5e in Studio."""

    plies_csv: str = "0,45,90"
    normal_force: float = 3.0
    spec: mujoco.MjSpec | None = None
    ply_names: list[str] = []
    orientations: list[float] = [0.0, 45.0, 90.0]
    runner: _StepLayupController | None = None

    def build_spec(self) -> mujoco.MjSpec:
        self.orientations = [float(x.strip()) for x in self.plies_csv.split(",") if x.strip()]
        if not self.orientations:
            self.orientations = [0.0]
        spec = build_base_spec()
        spec.modelname = "cfrp_hand_layup"
        spec.memory = 128 * 1024 * 1024
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        spec.option.timestep = prim.DT
        attach_ur5e(spec, base_pos=prim.BASE_POS)
        n = len(self.orientations)
        self.ply_names = []
        for idx, deg in enumerate(self.orientations):
            ply_name = f"ply_{idx}_{int(deg)}"
            self.ply_names.append(ply_name)
            z = prim.PLY_START[2] + (n - 1 - idx) * (2.5 * RADIUS)
            add_ply(spec, ply_name, orientation_deg=deg, pos=(prim.PLY_START[0], prim.PLY_START[1], z))
        return spec

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self.spec = self.build_spec()
        self.handle.set_model(
            self.spec,
            watch=[str(MOLD_XML_PATH), str(END_EFFECTOR_XML_PATH), str(UR5E_XML_PATH)],
        )
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self.runner = _StepLayupController(
            event.model, event.data, self.ply_names, self.orientations, self.normal_force
        )

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        if self.runner is not None:
            self.runner._init_scene()

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
        self.plies_csv = snapshot.plies_csv
        self.normal_force = snapshot.normal_force
        self.handle.reload()

    @messages.handler
    def on_start_layup(self, event: user_messages.StartLayupEvent) -> None:
        del event
        self.handle.dispatch(messages.ResetEvent())

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        if self.runner is None:
            return
        self.runner.step()
        if self.runner.step_k % 50 == 0:
            gap_mm = None
            if self.runner.ctx is not None:
                mg, _ = prim.mean_gap(event.model, event.data, self.runner.ply_names[self.runner.ply_idx])
                if np.isfinite(mg):
                    gap_mm = float(mg * 1000.0)
            self.handle.send_to_viewer(
                user_messages.LayupTelemetry(
                    sim_time=float(event.data.time),
                    phase=self.runner.phase,
                    current_ply=self.runner.ply_idx + 1,
                    total_plies=len(self.runner.ply_names),
                    mean_gap_mm=gap_mm,
                )
            )
