"""Side-by-side GIF or video: the frozen policy and method D on the same box from the same start."""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from estimator import learned_values  # noqa: E402
from harness import BoxCarry  # noqa: E402
from qp_grip import QPGrip  # noqa: E402

SIZE = 320  # pixels per side of one panel

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=3.5)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "media" / "compare.gif"), help=".gif or .mp4")
    args = ap.parse_args()

    env = BoxCarry()
    renderer = mujoco.Renderer(env.m, SIZE, SIZE)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.8, 100, -12
    font = ImageFont.load_default(16)
    grip_d = QPGrip(learned_values(ROOT / "models" / "estimator.pt", args.seed))
    clips = []
    for label, grip in [("frozen policy", None), ("+ grip controller (D)", grip_d)]:
        frames = []

        def capture(env, k):
            if k % 4:  # 50 Hz control -> 12.5 frames per second
                return
            cam.lookat[:] = [env.d.xpos[env.pelvis][0], env.d.xpos[env.pelvis][1], .6]
            renderer.update_scene(env.d, cam)
            img = Image.fromarray(renderer.render())
            ImageDraw.Draw(img).text((8, 8), f"{label}\n{args.mass} kg, friction {args.mu}", fill="white", font=font)
            frames.append(np.asarray(img))

        print(label, env.run(args.mass, args.mu, args.seed, grip=grip, on_step=capture))
        clips.append(frames)
    n = max(map(len, clips))
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]  # a run that ended in a fall holds its last frame
    frames = [np.hstack(pair) for pair in zip(*clips)]
    if args.out.endswith(".gif"):
        imageio.mimsave(args.out, frames, duration=80, loop=0)
    else:
        imageio.mimsave(args.out, frames, fps=12.5)
