"""Browser control panel.  python v1/gui.py  then open http://localhost:8080

Click boxes in the order you want them fetched. Click a box and then a slot to say where that box must go: the robot
still puts it back if it judges the carry too risky after weighing it."""
import argparse
import json
import threading
import time

import mujoco
import numpy as np
import viser

from draw import SLOT_COLOUR, say, slot_name
from experiment import METHODS, RECORDS, SETTINGS, rules
from planner import load_records
from task import Task, random_layout, score

PLAIN, CHOSEN = (225, 200, 150), (240, 150, 60)


class Stopped(Exception):
    """The operator pressed Stop. Not StopIteration: inside a generator Python turns that one into an error."""


class Wish:
    """A decision rule that respects the operator's choice of slot, but may still refuse."""

    def __init__(self, rule, wishes):
        self.rule, self.wishes, self.box = rule, wishes, None

    def decide(self, load, times, future):
        slot, reserved = self.wishes.get(self.box), set(self.wishes.values())
        allowed = {slot} if slot else set(times) - reserved
        free = lambda t: {s: x for s, x in t.items() if s in allowed}
        return self.rule.decide(load, free(times), [] if slot else [free(t) for t in future])


class App:
    def __init__(self, port, seed):
        self.settings = json.loads(SETTINGS.read_text())
        self.rules = rules(load_records(RECORDS), self.settings)
        self.task = Task(offset=self.settings["offset"], log=self.on_log)
        self.task.robot.on_step = self.on_step
        self.server = viser.ViserServer(host="127.0.0.1", port=port)     # this computer only, not the network
        self.server.scene.set_up_direction("+z")
        self.server.initial_camera.position, self.server.initial_camera.look_at = (-3.2, -5.2, 4.6), (2.4, .2, 0.)
        self.server.scene.add_grid("/floor", width=14, height=10, cell_size=.5)
        self.parts, self.boxes, self.marks, self.busy, self.stop = [], [], [], False, False
        self.add_robot()
        gui = self.server.gui
        self.seed = gui.add_number("Layout number", initial_value=seed, step=1)
        self.method = gui.add_dropdown("Decision rule", METHODS, initial_value="planner")
        self.speed = gui.add_slider("Speed limit (x real time)", min=1, max=8, step=1, initial_value=4)
        self.start = gui.add_button("Start")
        self.halt = gui.add_button("Stop")
        self.clear = gui.add_button("Clear my choices")
        self.plan, self.status = gui.add_markdown(""), gui.add_markdown("")
        self.seed.on_update(lambda _: self.show_layout())
        self.clear.on_click(lambda _: self.reset_choices())
        self.start.on_click(lambda _: self.launch())
        self.halt.on_click(lambda _: setattr(self, "stop", True))
        self.show_layout()

    def add_robot(self):
        m = self.task.robot.s.m
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_group[g] > 2:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            colour = tuple(int(255 * c) for c in m.geom_rgba[g][:3])
            self.parts.append((g, self.server.scene.add_mesh_simple(f"/robot/{g}", v, f, color=colour)))

    def show_layout(self):
        if self.busy:
            return
        self.layout = random_layout(int(self.seed.value))
        for h in self.boxes + self.marks:
            h.remove()
        self.boxes, self.marks = [], []
        scene = self.server.scene
        for i, b in enumerate(self.layout["boxes"]):
            h = scene.add_box(f"/box{i}", dimensions=(.28, .36, .35), color=PLAIN)
            h.on_click(lambda _, i=i: self.pick_box(i))
            self.boxes.append(h)
            self.marks.append(scene.add_label(f"/box{i}/name", f"Box {i + 1}", position=(0, 0, .3)))
        for name, (x, y) in self.layout["slots"].items():
            colour = tuple(int(255 * c) for c in SLOT_COLOUR[name.rstrip("12")])
            h = scene.add_box(f"/slot_{name}", dimensions=(.44, .52, .02), color=colour, position=(x, y, .01))
            h.on_click(lambda _, name=name: self.pick_slot(name))
            self.marks += [h, scene.add_label(f"/slot_{name}/name", slot_name(name).capitalize(), position=(0, 0, .15))]
        self.task.start(self.layout)
        self.draw()
        self.reset_choices()
        self.status.content = "Ready."

    def reset_choices(self):
        if not self.busy:
            self.order, self.wishes, self.last = [], {}, None
            self.show_choices()

    def pick_box(self, i):
        if not self.busy:
            if i not in self.order:
                self.order.append(i)
            self.last = i
            self.show_choices()

    def pick_slot(self, name):
        if not self.busy and self.last is not None:
            self.wishes = {b: s for b, s in self.wishes.items() if s != name}
            self.wishes[self.last] = name
            self.show_choices()

    def full_order(self):
        return self.order + [i for i in range(len(self.layout["boxes"])) if i not in self.order]

    def show_choices(self):
        for i, h in enumerate(self.boxes):
            h.color = CHOSEN if i in self.order else PLAIN
        self.plan.content = "**Plan**\n\n" + "\n".join(
            f"{n}. Box {i + 1}: {slot_name(self.wishes[i]) if i in self.wishes else 'the robot chooses'}"
            for n, i in enumerate(self.full_order(), 1))

    def launch(self):
        if not self.busy:
            self.busy, self.stop = True, False
            threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            self.lines, self.clock = [], None
            self.wish = Wish(self.rules[self.method.value], self.wishes)
            self.task.truth = self.method.value.startswith("true")
            rows = self.task.run(self.layout, self.wish, self.full_order())
            points, good, bad = score(rows)
            self.lines.append(f"**Finished:** {good} delivered, {bad} failed, score {points:+.0f}")
        except Stopped:
            self.lines.append("**Stopped.**")
        except Exception as e:
            self.lines.append(f"**Error:** {e}")
            raise
        finally:
            self.status.content = "\n\n".join(self.lines)
            self.busy = False

    def on_log(self, event, *a):
        if event == "go":
            self.wish.box = a[0]
        self.lines.append(say(event, *a))
        self.status.content = "\n\n".join(self.lines)

    def on_step(self, robot):
        if not self.busy:
            return
        if self.stop:
            raise Stopped
        if self.clock is None:
            self.clock = (time.perf_counter(), robot.t)
        if round(robot.t / .02) % 2 == 0:
            self.draw()
            ahead = (robot.t - self.clock[1]) / self.speed.value - (time.perf_counter() - self.clock[0])
            if ahead > 0:
                time.sleep(ahead)
            else:
                self.clock = (time.perf_counter(), robot.t)

    def draw(self):
        d, s, quat = self.task.robot.s.d, self.task.robot.s, np.zeros(4)
        with self.server.atomic():
            for g, h in self.parts:
                mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
                h.position, h.wxyz = d.geom_xpos[g].copy(), quat.copy()
            for i, h in enumerate(self.boxes):
                h.position, h.wxyz = d.xpos[s.box_ids[i]].copy(), d.xquat[s.box_ids[i]].copy()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--seed", type=int, default=300_000)
    a = a.parse_args()
    App(a.port, a.seed)
    print(f"Open http://localhost:{a.port} in your browser. Ctrl+C stops the program.", flush=True)
    while True:
        time.sleep(1)
