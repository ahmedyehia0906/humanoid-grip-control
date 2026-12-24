"""Side-by-side video of two methods on the same box and start."""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from harness import BoxCarry, constant_squeeze  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=3.5)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "media" / "failure.mp4"))
    args = ap.parse_args()

    env = BoxCarry()
    renderer = mujoco.Renderer(env.m, 480, 480)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.8, 100, -12
    font = ImageFont.load_default(20)
    clips = []
    for label, grip in [("A: frozen policy", None), ("B: + 30 N squeeze", constant_squeeze(30))]:
        frames = []

        def capture(env, k):
            if k % 2:  # 25 fps
                return
            cam.lookat[:] = [env.d.xpos[env.pelvis][0], env.d.xpos[env.pelvis][1], .6]
            renderer.update_scene(env.d, cam)
            img = Image.fromarray(renderer.render())
            ImageDraw.Draw(img).text((10, 10), f"{label}   {args.mass} kg, mu {args.mu}", fill="white", font=font)
            frames.append(np.asarray(img))

        print(label, env.run(args.mass, args.mu, args.seed, grip=grip, on_step=capture))
        clips.append(frames)
    n = max(map(len, clips))
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]
    imageio.mimsave(args.out, [np.hstack(pair) for pair in zip(*clips)], fps=25)
