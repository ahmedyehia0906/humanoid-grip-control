"""Learning curves of the residual policy, one line per seed (results/residual_s*_curve.csv)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 20  # iterations in the moving average

if __name__ == "__main__":
    fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for path in sorted(ROOT.glob("results/residual_s*_curve.csv")):
        rows = list(csv.DictReader(path.open()))
        steps = np.array([float(r["steps"]) for r in rows]) / 1e6
        for a, key in zip(ax, ["success", "squeeze", "lift"]):
            y = np.convolve([float(r[key]) for r in rows], np.ones(WINDOW) / WINDOW, mode="valid")
            a.plot(steps[WINDOW - 1:], y, label=path.stem.split("_")[1])
    for a, label in zip(ax, ["training success rate", "squeeze per hand [N]", "lift per hand [N]"]):
        a.set_ylabel(label)
        a.grid(alpha=.3)
    ax[0].legend(title="seed")
    ax[2].set_xlabel("environment steps [million]")
    fig.suptitle("Method E training (random mass 0.5-6 kg, friction 0.3-1.2)")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / "learning.png", dpi=130)
