"""Slip plot: the same 3.5 kg box and start, without (A) and with (B) a constant 30 N squeeze."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnose import Recorder  # noqa: E402
from harness import BoxCarry, constant_squeeze  # noqa: E402

MASS, MU, SEED, DT = 3.5, 1.0, 1, 0.02


def slip_onset(a):
    """First time the box leaves the floor and then slides on a hand faster than 10 cm/s for 0.1 s."""
    lifted = np.argmax(a["box_z"] > a["box_z"][0] + .03)
    sliding = ((a["slip_speed"][:, :2] > .10) & (a["normal"][:, :2] > 1)).any(1)
    for k in range(lifted, len(sliding) - 5):
        if sliding[k:k + 5].all():
            return a["step"][k] * DT
    return None


if __name__ == "__main__":
    env = BoxCarry()
    ref = env.policy.refmotion
    ref_z = ref.body_pos_w[:, ref.body_names.index("mybox"), 2]
    runs = {"A: frozen policy (fails)": None, "B: + 30 N squeeze (succeeds)": constant_squeeze(30)}
    fig, ax = plt.subplots(5, 2, figsize=(10, 11), sharex=True, sharey="row")
    for col, (title, grip) in enumerate(runs.items()):
        rec = Recorder(env)
        result = env.run(MASS, MU, SEED, grip=grip, on_step=rec)
        a = rec.arrays()
        t = a["step"] * DT
        onset = slip_onset(a)
        print(title, result, "slip onset [s]:", onset)
        touching = a["normal"][:, :2] > 1
        ratio = np.where(touching, a["tangential"][:, :2] / (MU * a["normal"][:, :2] + 1e-9), np.nan)
        speed = np.where(touching, a["slip_speed"][:, :2], np.nan)
        for hand, label in enumerate(["left arm", "right arm"]):
            for row, y in enumerate([a["normal"][:, hand], a["tangential"][:, hand], ratio[:, hand], speed[:, hand]]):
                ax[row, col].plot(t, y, lw=1, label=label)
        ax[4, col].plot(t, a["box_z"], label="box")
        ax[4, col].plot(t, ref_z[1:len(t) + 1], "k--", lw=1, label="reference")
        for row in range(5):
            if onset is not None:
                ax[row, col].axvline(onset, color="red", ls=":", label="slip starts" if row == 4 else None)
            ax[row, col].grid(alpha=.3)
        ax[0, col].set_title(title)
        ax[4, col].set_xlabel("time [s]")
    for row, label in enumerate(["normal force [N]", "tangential force [N]", "tangential / (mu · normal)",
                                 "sliding speed [m/s]", "box height [m]"]):
        ax[row, 0].set_ylabel(label)
    ax[3, 0].set_ylim(0, .6)
    ax[0, 0].legend()
    ax[4, 0].legend()
    fig.suptitle(f"{MASS} kg box, friction {MU}, seed {SEED} (forces from the simulator, summed per arm)")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / "slip.png", dpi=130)
