"""The second base policy (box onto a cart, then pull the cart) on development seeds, with the settings of the box task."""
import argparse
from dataclasses import replace

from evaluate import ROOT, run_jobs, save_csv
from qp_grip import QPParams

MASSES, FRICTIONS, SEEDS = [1, 2, 3, 4], [.5, .7, 1.0], range(901, 921)
QP = lambda margin: replace(QPParams(), margin=margin)
# name -> (method in evaluate.py, setting chosen on the box task)
METHODS = {"A": ("A", None), "B-tuned": ("B", 40), "C": ("C", QP(1.5)), "D": ("D", QP(1.75)),
           "C-total": ("C-total", QP(5)), "D-total": ("D-total", QP(5)),
           "D-total-1": ("D-total", QP(1))}  # the winner on the margins 1 to 2 that the other methods used

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["A", "B-tuned", "C", "D"], choices=list(METHODS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="dev_cart.csv")
    args = ap.parse_args()
    cells = [(mass, mu, s) for mass in MASSES for mu in FRICTIONS for s in SEEDS]
    jobs = [(METHODS[name][0], *cell, METHODS[name][1]) for name in args.methods for cell in cells]
    rows = run_jobs(jobs, args.workers, task="cart")
    for i, r in enumerate(rows):
        r["method"] = args.methods[i // len(cells)]
    save_csv(ROOT / "results" / args.out, rows)
    print("successes of", len(SEEDS), "for frictions", FRICTIONS)
    for name in args.methods:
        mine = [r for r in rows if r["method"] == name]
        share = lambda key: sum(r[key] for r in mine) / len(mine)
        count = [[sum(r["success"] for r in mine if (r["mass"], r["mu"]) == (mass, mu)) for mu in FRICTIONS] for mass in MASSES]
        print(f"{name:8} success {share('success'):.3f}  placed {share('placed'):.3f}  fell {share('fell'):.3f}  "
              f"squeeze {share('squeeze_n'):5.1f}  " + "  ".join(f"{m} kg {c}" for m, c in zip(MASSES, count)), flush=True)
