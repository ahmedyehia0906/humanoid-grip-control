"""Pictures of a run: MuJoCo frames with the slots on the floor and a line of text that says what the robot decides."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SLOT_COLOUR = {"near": (.13, .55, .45), "far": (.33, .29, .72)}


def slot_name(slot):
    """near1 -> near slot, far2 -> far slot 2"""
    return "near slot" if slot.startswith("near") else f"far slot {slot[3:]}"


def say(event, *a):
    """One line for the viewer about an event of Task.log."""
    if event == "go":
        return f"Going to box {a[0] + 1}"
    if event == "decide":
        i, lift, slot, _ = a
        what = "too risky, putting it back" if slot is None else slot_name(slot)
        return f"Box {i + 1}: about {lift.mass:.1f} kg, friction {lift.mu:.2f}  >  {what}"
    return f"Box {a[0] + 1}: {'put back' if a[1] == 'back' else a[1]}"


def font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Camera:
    def __init__(self, model, slots, size=(960, 540)):
        self.w, self.h = size
        model.vis.global_.offwidth, model.vis.global_.offheight = size
        self.r = mujoco.Renderer(model, self.h, self.w)
        self.slots, self.font = slots, font(22)
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = [2.3, 0, .3]
        self.view.distance, self.view.azimuth, self.view.elevation = 7.6, 148, -27

    def frame(self, data, text, title=""):
        self.r.update_scene(data, self.view)
        scene = self.r.scene
        for name, (x, y) in self.slots.items():
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, [.2, .24, .004], [x, y, .004], np.eye(3).ravel(),
                                np.array([*SLOT_COLOUR[name.rstrip("12")], 1.], np.float32))
            scene.ngeom += 1
        image = Image.fromarray(self.r.render())
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, self.h - 46, self.w, self.h], fill=(24, 24, 28))
        draw.text((16, self.h - 38), text, font=self.font, fill=(255, 255, 255))
        if title:
            draw.rectangle([0, 0, self.w, 40], fill=(24, 24, 28))
            draw.text((16, 6), title, font=self.font, fill=(255, 255, 255))
        return np.asarray(image)

    def close(self):
        self.r.close()
