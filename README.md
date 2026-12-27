# Grip control on top of a frozen humanoid policy

**In MuJoCo, adding controlled hand forces to a frozen Unitree G1 box-carry policy raised its success rate over a grid of box masses and frictions from 22.4% to 46.3%, without changing the policy.** A constant squeeze reaches 36.3%.

![Same 3.5 kg box, same start: the frozen policy drops it, the grip controller carries it](media/compare.gif)

Research question: how much payload and friction robustness can be recovered from a frozen humanoid policy by grip-force control alone, and is a model-based QP better than a constant squeeze or a small learned residual?

## Why the frozen policy fails

With a 3.5 kg box the hands start sliding on the box 2.32 s into the episode. The box only reaches 0.37 m (the reference motion goes to 0.82 m) and the robot falls at 5.1 s. With 30 N of added squeeze per hand, the same start succeeds ([numbers](results/v1/slip.csv)).

![Contact forces and sliding speed, frozen policy against a 30 N squeeze](media/slip.png)

## Method

The policy is never retrained. The controller adds joint torques `tau += J^T f` to the arms, where `f` is a force at each wrist (inward, forward, up) and `J` is the wrist Jacobian.

```mermaid
flowchart LR
    R[Reference motion] --> P[Frozen HAIC policy, 50 Hz]
    S[Joints, torques, IMU] --> P
    S --> E[Estimator: mass, friction, slip]
    E --> Q[QP: hand forces f]
    P --> A((+))
    Q -->|J^T f| A
    A --> M[PD and torque limits, 500 Hz]
```

At each control step the QP (OSQP, about 3 ms) solves

```math
\min_{f}\; w_s\Big(\sum_h u_h-\alpha mg\Big)^2+w_n\sum_h (n_h-n^*)^2+w_f\lVert f\rVert^2+w_d\lVert f-f_{prev}\rVert^2
```

subject to, for each hand `h`, `5 ≤ n_h ≤ 60` N and `|forward_h|, |u_h| ≤ (mu/√2) n_h` (a linear friction cone), and for each arm joint `|tau_policy + J^T f| ≤ tau_max`. The wanted squeeze is `n* = 1.75 (1 + 0.5 p_slip) m g / (2 mu)`, clipped to the same limits. Development runs chose `alpha = 0` (no lift bias). Where the policy alone already exceeds a torque limit, the force may add up to 1 Nm more.

The **estimator** is a small GRU that reads 0.5 s of joint positions, velocities, commanded torques, targets, IMU and motion phase, with added sensor noise. On held-out episodes it is off by 0.20 kg in mass (predicting the average: 1.23 kg) and 0.05 in friction (0.19), and its slip warning has 85% precision and 84% recall ([details](results/v1/estimator.csv)).

| | Method | Knows mass and friction |
|---|---|---|
| A | Frozen policy alone | no |
| B | Constant 30 N squeeze | no |
| C | QP | true values (simulator only) |
| D | QP with the estimator (**main method**) | estimated |
| E | Small PPO network that outputs squeeze and lift, 5M steps, 3 seeds | no (its critic does, in training) |

## Results

7 masses (1 to 5 kg) × 4 frictions (0.35, 0.5, 0.7, 1.0) × 50 seeds = 1400 episodes per method. Settings were frozen first; the test seeds (10001 to 10050) were run once. Success means the robot does not fall (pelvis never below 0.3 m and standing at the end), holds the box above 0.35 m through the carry and moves it more than 1 m.

| Method | Success (95% Wilson) | Falls | Box drops | Mean squeeze | Arm torque saturated |
|---|---|---|---|---|---|
| A | 22.4% (20.3–24.6) | 1077 | 180 | 0 N | 17% |
| B | 36.3% (33.8–38.8) | 878 | 272 | 30 N | 48% |
| C | 44.1% (41.6–46.8) | 762 | 346 | 40 N | 56% |
| D | **46.3%** (43.7–48.9) | 747 | 334 | 34 N | 47% |
| D without slip signal | 43.9% (41.3–46.5) | 776 | 359 | 33 N | 46% |
| E, mean of 3 seeds | 48.3% (47.1, 50.1, 47.6) | 711 | 282 | 22 N | 53% |

A box drop means the box rose at least 10 cm but was not held through the carry. Saturation is the share of control steps in the grip phase with any arm joint at its limit. Raw data: [test.csv](results/v1/test.csv), [summary](results/v1/test_summary.csv).

![Success against box mass for each friction](media/results.png)

- **D beats the constant squeeze by 10 points**, and the slip signal is worth about 2 of them.
- **A QP or a learned residual?** E averages 2 points above D, but its seeds land 1 to 4 points above it. I would not call that a clear win. E does better with heavy boxes and usually worse around 3 kg at friction 0.5.
- **C is not an upper bound.** With the true values it scored 2 points below D. I have not found out why.
- **Added force can hurt.** With a 1 kg box at friction 0.35, the frozen policy succeeds 62% of the time, D 24% and B 0%.

## Limitations

- Simulation only. Nothing here has run on a real robot.
- One base policy, one motion, one box shape, flat ground.
- Almost nothing works at friction 0.35, above 3.5 kg at friction 0.5, or at 5 kg with friction 0.7.
- The friction value applies to every contact of the box, including with the floor.
- Friction can probably be estimated this well only because simulated contact is clean.
- The added forces use the simulator's exact Jacobian and apply torques ideally.
- The timing of the grip phase is taken from the reference motion.
- The only randomness between seeds is a small change of start pose and box position, plus sensor noise. That noise is added only to the inputs of the estimator and of E; the base policy and the QP read joint states exactly.
- The 30 N of method B was never tuned, while the QP's margin was (on development seeds, with C, and then reused for D).
- The fall rule was changed during development: tilt alone no longer counts, because the robot bends far over to set down a heavy box.

## Run it

Windows, Python 3.11. The last command repeats the test grid (11,200 episodes, about 50 minutes on 6 CPU cores).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python setup_third_party.py
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\final_eval.py --out results\test_rerun.csv
```

## Credits

The base policy, the reference motion and the robot model are **not mine**. They come from HAIC (*Humanoid Agile Object Interaction Control*, RSS 2026, [arXiv 2602.11758](https://arxiv.org/abs/2602.11758)) through [Cybercal/HOIC-baseline](https://github.com/Cybercal/HOIC-baseline); the training code is at [ldt29/HAIC](https://github.com/ldt29/HAIC). Neither repository has a licence file, so nothing from them is copied here: `setup_third_party.py` clones them at a fixed commit.

Related work: SplitAdapter ([arXiv 2606.03297](https://arxiv.org/abs/2606.03297)).

The code in this repository is under the [MIT licence](LICENSE).
