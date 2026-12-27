"""Does the estimator confuse hand friction with floor friction? 2 x 2 table with a 2 kg box and a 30 N squeeze."""
import argparse

import numpy as np

from evaluate import MODEL, ROOT, save_csv
from estimator import OnlineEstimator
from harness import BoxCarry, constant_squeeze

MASS, STEPS_IN = 2.0, 24  # box mass, control steps into the grip window at which the estimate is read
SEEDS = range(901, 909)   # starts the estimator was not trained on

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--out", default=str(ROOT / "results" / "friction_check.csv"))
    args = ap.parse_args()
    env, rows, squeeze = BoxCarry(), [], constant_squeeze(30)
    for mu in (.4, 1.0):
        for floor_mu in (.4, 1.0):
            mass_hat, mu_hat = [], []
            for seed in SEEDS:
                online = OnlineEstimator(args.model, seed)
                env.start(MASS, mu, seed, floor_mu)
                while env.k <= env.grip_window[0] + STEPS_IN:
                    out, active = env.observe(), env.k >= env.grip_window[0]
                    if active:
                        values = online(env, env.k, out)
                    env.advance(squeeze(env, env.k, out) if active else None)
                mass_hat.append(values[0])
                mu_hat.append(values[1])
            rows.append(dict(hand_mu=mu, floor_mu=floor_mu, matched=mu == floor_mu, starts=len(SEEDS), true_mass=MASS,
                             mu_estimate=round(float(np.mean(mu_hat)), 3), mass_estimate=round(float(np.mean(mass_hat)), 3),
                             mass_abs_error=round(float(np.mean(np.abs(np.array(mass_hat) - MASS))), 3)))
            print(rows[-1], flush=True)
    save_csv(args.out, rows)
