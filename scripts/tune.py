"""Try every setting of every tunable method on the same development starts, and save all of them to results/tune.csv.

All 28 cells of the test grid, seeds 901-920. tune_report.py picks the winners. The -total methods came later, in their own file:
python scripts/tune.py --methods C-total D-total --out results/tune_total.csv
python scripts/tune.py --methods D-total C-total --margins 3 4 5 6 --out results/tune_total_wide.csv
"""
import argparse
import time
from dataclasses import replace

from evaluate import ROOT, run_jobs, save_csv
from final_eval import FRICTIONS, MASSES
from qp_grip import QPParams

SEEDS = range(901, 921)
SQUEEZES = [25, 30, 35, 40, 45, 50]     # [N], method B
MARGINS = [1, 1.25, 1.5, 1.75, 2]       # the other methods
SLIP_GAIN = QPParams().slip_gain
# name -> (method in evaluate.py, slip gain). S and C use true values, which have no slip signal.
WITH_MARGIN = {"S": ("S", 0), "S-est": ("S-est", SLIP_GAIN), "C": ("C", 0), "D": ("D", SLIP_GAIN), "D-noslip": ("D", 0),
               "C-total": ("C-total", 0), "D-total": ("D-total", SLIP_GAIN)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--methods", nargs="+", default=["A", "B", *WITH_MARGIN], choices=["A", "B", *WITH_MARGIN])
    ap.add_argument("--margins", type=float, nargs="+", default=MARGINS)
    ap.add_argument("--out", default=str(ROOT / "results" / "tune.csv"))
    args = ap.parse_args()
    settings = [("A", "A", "", None)] + [("B", "B", n, n) for n in SQUEEZES]
    settings += [(name, method, margin, replace(QPParams(), margin=margin, slip_gain=gain))
                 for name, (method, gain) in WITH_MARGIN.items() for margin in args.margins]
    settings = [s for s in settings if s[0] in args.methods]
    rows, start = [], time.time()
    for name, method, value, setting in settings:
        block = run_jobs([(method, mass, mu, s, setting) for mass in MASSES for mu in FRICTIONS for s in SEEDS], args.workers)
        rows += [{**r, "method": name, "setting": value} for r in block]
        save_csv(args.out, rows)  # after every setting, so a stopped run is not lost
        print(f"{name:<9} {value:<5} success {sum(r['success'] for r in block) / len(block):.3f}  {time.time() - start:.0f} s", flush=True)
