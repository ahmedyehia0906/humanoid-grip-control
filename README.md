# A humanoid that weighs boxes by lifting them

A simulated Unitree G1 walks to boxes that look identical, lifts each one, feels how heavy and how slippery it is, and then decides: carry it to a far slot, to a near slot, or put it back.

![Left: carries every box, drops one and falls. Right: puts the 4 kg box back and delivers the other two.](media/v1_demo.gif)

*The same three boxes, 4 times real speed. Left: the robot ignores the load. Right: it uses what it felt. This layout was picked because it shows the idea well; it is not typical evidence. ([video](media/v1_demo.mp4))*

The project has two parts, and the second is built on the first:

| | Question | Where |
|---|---|---|
| **Part 2, new** | Can the robot learn a box's load by lifting it, and use that to decide where the box can go? | this section, details in [v1/](v1/README.md) |
| **Part 1** | Can a frozen humanoid policy carry heavier and more slippery boxes if only the grip force is controlled? | [below](#grip-control-on-top-of-a-frozen-humanoid-policy) |

## Architecture

Each layer answers one question and gives a simpler order to the layer below. The higher the layer, the slower it runs.

```mermaid
flowchart TB
    OP["<b>Operator</b><br/>order and slots in a browser panel"]
    PL["<b>Planner</b>, once per box<br/>far, near or put back?<br/>dynamic program on a learned carry model"]
    RT["<b>Route</b>, once per walk<br/>A* on a 10 cm grid"]
    WG["<b>Weighing network</b>, once per lift<br/>GRU on 1.6 s of arm signals"]
    WK["<b>Walking policy</b>, 50 Hz<br/>NVIDIA GR00T, frozen<br/>legs and waist"]
    BX["<b>Box policy</b>, 50 Hz<br/>HAIC, frozen<br/>lift and put down"]
    GR["<b>Grip layer</b>, from part 1<br/>added squeeze J^T f<br/>and a stiff arm hold for the carry"]
    PD["<b>PD and torque limits</b>, 500 Hz"]
    SIM["<b>Unitree G1 and boxes</b> in MuJoCo"]

    OP -->|order, slots| PL
    PL -->|box, slot| RT
    RT -->|walking speed| WK
    PL -->|lift, put down| BX
    BX -->|arm signals of the lift| WG
    WG -->|mass, friction| PL
    WK -->|target angles| PD
    BX -->|target angles| PD
    GR -->|extra torque| PD
    PD --> SIM

    classDef own fill:#1f45d6,stroke:#1f45d6,color:#ffffff
    classDef frozen fill:#f4eadd,stroke:#8f5c2b,color:#1b1712
    class OP,PL,RT,WG,GR own
    class WK,BX,SIM,PD frozen
```

Blue: built in this project. Light: borrowed policies, and the simulated robot with its standard joint control. There is no camera, map building or language command yet: box and robot positions come from the simulator, with noise.

Part 2 uses the plain constant squeeze of part 1 (40 N per hand), not its QP. The weighing network has the idea of part 1's estimator, but it is a new one, trained on lifts that follow a walk.

## Results of part 2

400 unseen layouts of three boxes. Settings and pass mark were fixed first, and the test was run once. Score: delivered boxes minus failed carries, per layout.

| Method | Score | Delivered | Failed |
|---|---|---|---|
| Ignore the load | 0.36 | 1.32 | 0.96 |
| Best weight limits | 0.79 | 1.22 | 0.43 |
| Best limit on the chance of success | 0.87 | 1.26 | 0.40 |
| **Planner** | **0.85** | **1.30** | **0.45** |
| Planner with the true values | 0.89 | 1.30 | 0.41 |

- **Feeling the load pays off.** The planner beats ignoring the load by 55 points out of 100 (95% interval 41 to 70), entirely through fewer failures: it delivers slightly fewer boxes. This was a secondary comparison.
- **The main claim missed its pass mark.** The planner had to beat the best weight limits by 10 points, with an interval above zero. It reached +6.8 (-5.1 to +17.7). A box that fell while being put back was scored as a failure, although the plan can be read as 0 for it; scored that way it is +8.6 (-2.1 to +18.6), which misses too. The weight limits also use the weight felt in the lift.
- **Contents and box size matter.** With realistic arm motors, 33 of 60 centred boxes were delivered, but only 21 of 60 when the contents slide. A box 4 cm narrower reads 1.0 kg too light.
- **The hold is not ready for a real robot.** One shoulder works at about 21.5 of 25 Nm during the carry. A cooler hold that computes the push at both contact points of each arm needs 23% less heat, but it loses more centred boxes, and it lets boxes with sliding contents tilt badly.

More: [guide and full results](v1/README.md), [arms with realistic motors](v1/ARMS.md), [rules of the main test](v1/PROTOCOL.md), [rules of the arm test](v1/ARMS_PROTOCOL.md).

## Run part 2

Windows, Python 3.11, on the CPU:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt scikit-learn viser
.venv\Scripts\python setup_third_party.py      # HAIC code and policy
.venv\Scripts\python v1\get_walker.py          # NVIDIA's walking policies
.venv\Scripts\python v1\gui.py                 # then open http://localhost:8080
```

## What is where

| Folder | Content |
|---|---|
| `v1/` | Part 2: planner, routes, skills, weighing, control panel, experiments and their results |
| `src/`, `scripts/` | Part 1: grip controllers, estimator, evaluation. Part 2 uses its simulation harness |
| `results/`, `models/`, `media/` | Data, networks and figures. `results/v1` and `models/v1` are the first version **of part 1**, not part 2 |
| branch [`v0-grip-control`](https://github.com/ahmedyehia0906/humanoid-grip-control/tree/v0-grip-control) | The repository as it was before part 2 |

The walking policy comes from [NVIDIA GR00T whole-body control](https://github.com/NVlabs/GR00T-WholeBodyControl) under NVIDIA's own licence. `get_walker.py` downloads it; it is not included here. The credits for the box policy are at the end.

---

# Grip control on top of a frozen humanoid policy

**With good grip, the robot carries every box from 1 to 3 kg, where the original policy manages 72%. It starts to fail at about 4 kg, or when the box is slippery.** The policy itself is never changed; only controlled hand forces are added. Simulation (MuJoCo), 1400 runs per method:

| Boxes | Runs | Frozen policy alone | Constant squeeze | **Controller (D)** | Small learned residual (E) |
|---|---|---|---|---|---|
| 1 to 3 kg, good grip | 300 | 72% | 100% | **100%** | 99.6% |
| 3.5 kg, good grip | 100 | 0% | 97% | **98%** | 99% |
| 4 to 5 kg, good grip | 300 | 0% | 27% | **36%** | 59% |
| 1 to 3 kg, medium grip | 150 | 30% | 61% | **71%** | 66% |
| 3.5 to 5 kg, medium grip | 200 | 0% | 0% | **3%** | 0% |
| Any weight, very slippery | 350 | 6% | 0% | **4%** | 1% |
| *Average over all* | *1400* | *20%* | *41%* | ***45%*** | *49%* |

Good grip is a hand friction of 0.7 or 1.0, medium 0.5, very slippery 0.35. E is the mean of three training seeds.

**Why test boxes that are too hard?** To find where the method stops working, and because easy boxes cannot tell the methods apart: up to 3 kg with good grip, the controller and the constant squeeze both reach 100%. The average depends on how many hard boxes are in the test, so it is not the chance of carrying a normal box. For 10 of the 28 combinations of weight and friction, no method got above 2%.

**In numbers: adding controlled hand forces to a frozen Unitree G1 box-carry policy raised its success rate over a grid of box masses and hand frictions from 20.3% to 45.1%, without changing the policy. The best constant squeeze, tuned on the same development starts, reaches 40.7%.** So most of the gain comes from squeezing at all, and the controller adds 4.4 points (95% interval 2.7 to 6.0). A small learned residual does better still (48.5%), and on a second base policy all four grip controllers I tested made things worse.

![Same 3.5 kg box, same start: the frozen policy drops it, the grip controller carries it](media/compare.gif)

Research question: how much payload and friction robustness can be recovered from a frozen humanoid policy by grip-force control alone, and is a model-based QP better than a constant squeeze or a small learned residual?

## Why the frozen policy fails

With a 3.5 kg box the hands slide on the box from 2.32 s into the episode, just after it leaves the floor. The search for sliding starts once the box has risen 3 cm. The box only reaches 0.32 m (the reference motion goes to 0.82 m) and the robot falls at 5.2 s. With 40 N of added squeeze per hand, the same start succeeds ([numbers](results/slip.csv)).

![Contact forces and sliding speed, frozen policy against a 40 N squeeze](media/slip.png)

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

At each control step the QP (OSQP, about 1 ms) solves

```math
\min_{f}\; w_s\Big(\sum_h u_h-\alpha mg\Big)^2+w_n\sum_h (n_h-n^*)^2+w_f\lVert f\rVert^2+w_d\lVert f-f_{prev}\rVert^2
```

subject to, for each hand `h`, `5 ≤ n_h ≤ 60` N and `|forward_h|, |u_h| ≤ (mu/√2) n_h` (a linear friction cone), and for each arm joint `|tau_policy + J^T f| ≤ tau_max`. The wanted squeeze is `n* = 1.75 (1 + 0.5 p_slip) m g / (2 mu)`, clipped to the same limits. Development runs chose `alpha = 0` (no lift bias). Where the policy alone already exceeds a torque limit, the force may add up to 1 Nm more.

The **estimator** is a small GRU that reads 0.5 s of joint positions, velocities, commanded torques, targets, IMU and motion phase, with added sensor noise. On held-out episodes it is off by 0.21 kg in mass (predicting the average: 1.25 kg) and 0.05 in hand friction (0.19), and its slip signal has 85% precision and 85% recall ([details](results/estimator.csv)). That counts hands that are already sliding. As a pure warning, before any sliding, it is weaker: about 73% precision and 76% recall in a later check on 130 of the held-out episodes. Hand friction and floor friction are drawn separately, so it cannot read one from the other.

| | Method | Knows mass and friction |
|---|---|---|
| A | Frozen policy alone | no |
| B | Constant squeeze, 40 N after tuning | no |
| S-est | The formula for `n*` with the estimator, applied directly without the QP | estimated |
| C | QP | true values (simulator only) |
| D | QP with the estimator (**main method**) | estimated |
| D-total | D, but `n*` is the total squeeze: what the policy already presses is subtracted | estimated |
| E | Small PPO network that outputs squeeze and lift, 5M steps, 3 seeds | no (its critic does, in training) |

**Tuning.** The squeeze of B and the margin (1.75 in the formula above) of S-est, C, D and D-total were each chosen by average success over all 28 cells on the same 20 development seeds, 901 to 920 ([table](results/tune_summary.csv), [figure](media/tuning.png)). E was not retuned.

## Results

7 masses (1 to 5 kg) × 4 hand frictions (0.35, 0.5, 0.7, 1.0) × 50 seeds = 1400 episodes per method, with the box-floor friction drawn between 0.4 and 1.2 for each seed. Settings were frozen first; the test seeds (20001 to 20050) were run once. Success means the robot does not fall (pelvis never below 0.3 m and standing at the end), holds the box above 0.35 m through the carry and moves it more than 1 m.

| Method | Success (95% Wilson) | Falls | Box drops | Mean added squeeze | Arm torque saturated |
|---|---|---|---|---|---|
| A | 20.3% (18.3–22.5) | 1103 | 256 | 0 N | 16% |
| B, 40 N (tuned) | 40.7% (38.2–43.3) | 821 | 288 | 40 N | 57% |
| B, 30 N (old, untuned) | 36.5% (34.0–39.1) | 878 | 293 | 30 N | 47% |
| S-est | 37.4% (34.9–40.0) | 866 | 493 | 38 N | 53% |
| C | 42.7% (40.1–45.3) | 763 | 366 | 36 N | 53% |
| D | **45.1%** (42.5–47.7) | 765 | 366 | 36 N | 48% |
| D without slip signal | 43.6% (41.0–46.2) | 780 | 370 | 35 N | 48% |
| D-total | 38.6% (36.1–41.2) | 849 | 440 | 44 N | 61% |
| E, mean of 3 seeds | 48.5% (47.5, 49.4, 48.6) | 709 | 312 | 22 N | 52% |

A box drop means the box rose at least 10 cm but was not held through the carry. Saturation is the share of control steps in the grip phase with any arm joint at its limit. Raw data: [test_box.csv](results/test_box.csv), [summary](results/test_box_summary.csv).

![Success against box mass for each hand friction](media/results.png)

### What each part adds

All methods ran the same 1400 starts, so they can be compared start by start. **Only D against B was planned as the main test**; the other rows are secondary and not corrected for multiple tests.

| Comparison | Difference (95% interval) | Wins / losses | p (exact McNemar) |
|---|---|---|---|
| **D − B: the main test** | +4.4 (+2.7 to +6.0) | 107 / 46 | 9 × 10<sup>-7</sup> |
| S-est − B: knowing the load | −3.3 (−4.5 to −2.1) | 24 / 70 | 2 × 10<sup>-6</sup> |
| D − S-est: adding the QP | +7.6 (+5.9 to +9.4) | 135 / 28 | 5 × 10<sup>-18</sup> |
| D − D without slip: the slip signal | +1.5 (+0.3 to +2.7) | 44 / 23 | 0.014 |
| D − C: estimated load, slip signal and margin 1.75 against true load, no slip signal and margin 1.5 | +2.4 (+0.8 to +3.9) | 86 / 53 | 0.0064 |
| D without slip − C: closer to estimated against true load (added later) | +0.9 (−0.5 to +2.2) | 65 / 53 | 0.31 |
| D-total − D: counting the policy's own squeeze | −6.4 (−8.2 to −4.7) | 43 / 133 | 7 × 10<sup>-12</sup> |
| E seed 1 − D | +2.4 (+0.5 to +4.4) | 112 / 78 | 0.016 |
| E seed 2 − D | +4.3 (+2.6 to +6.0) | 115 / 55 | 5 × 10<sup>-6</sup> |
| E seed 3 − D | +3.5 (+1.3 to +5.9) | 113 / 64 | 3 × 10<sup>-4</sup> |

The intervals resample whole seeds, because one seed gives all 28 cells the same start. The p-values ignore this, so they can look too certain. Data: [test_pairs.csv](results/test_pairs.csv).

- **D beats the tuned constant squeeze, by a small margin.** It wins at hand friction 0.5 with 3 kg (70% against 0%) and at 0.7 with 4 to 4.5 kg. It loses at 0.5 with 1 kg (58% against 100%) and, averaged over masses, at friction 1.0 (72.6% against 74.3%).
- **Knowing the load is not enough.** The same formula without the QP is worse than a constant 40 N. The gain only appears with the QP, which respects the torque limits. An earlier version of this text also credited its smoothing; in a small later check on development starts, switching the smoothing off changed little, while switching the torque limits off removed the gain.
- **The learned residual is better than the QP.** All three seeds of E beat D, by 2.4 to 4.3 points. E is stronger with heavy boxes at friction 0.7 and 1.0; D is stronger at friction 0.5 with 3 kg (70% against 22%).
- **C is not an upper bound.** With the true values it scored 2.4 points below D, but the two also differ in the slip signal and in the margin. Without the slip signal the gap is 0.9 points and not clear (interval −0.5 to +2.2), so this does not show that estimates beat true values.
- **Counting the policy's own squeeze made it worse.** D-total is 6.4 points below D. The formula is a workable rule for the *added* force, not a model of the total force.
- **Added force can hurt.** With a 1 kg box at friction 0.35, the frozen policy succeeds 44% of the time, D 26% and B 2%.

### Second base policy: it does not transfer

The same controllers, with nothing retuned or retrained, on a second frozen HAIC policy that puts a box onto a cart: 4 masses (1 to 4 kg) × 3 hand frictions (0.5, 0.7, 1.0) × the same 50 seeds = 600 episodes per method. Success means the box lies on the cart 0.8 s after put-down and the robot does not fall.

| Method | Success (95% Wilson) | Box on cart | No fall | Against A |
|---|---|---|---|---|
| A | **55.7%** (51.7–59.6) | 67.8% | 56.7% |  |
| B, 40 N | 20.5% (17.5–23.9) | 33.3% | 21.3% | −35.2 (−39.8 to −30.5) |
| C | 35.8% (32.1–39.7) | 50.0% | 36.8% | −19.8 (−23.7 to −16.0) |
| D | 21.3% (18.2–24.8) | 31.5% | 21.8% | −34.3 (−38.3 to −30.5) |
| D-total | 13.8% (11.3–16.8) | 19.3% | 14.0% | −41.8 (−45.3 to −38.2) |

**All four grip controllers made this policy worse**, and D is no better than the constant squeeze here (p = 0.68). The estimator barely transfers: in a [check](results/check_transfer.csv) on this task it was off by 1.2 to 1.6 kg in mass and 0.20 to 0.24 in friction. That is not the only reason, because C knows the true values and still loses 20 points. The gain on the first task should not be expected on another policy without new tuning. Data: [test_cart.csv](results/test_cart.csv), [summary](results/test_cart_summary.csv).

![Success on the cart task against box mass](media/cart.png)

## Related work

- **Forces on top of an existing controller.** [KPI](https://arxiv.org/abs/2609.36151) sits between a trajectory source and an unmodified whole-body tracker, and adapts arm stiffness, damping and feedforward to hold a wanted force range, including box transport on a real humanoid. [Ctrl-F](https://arxiv.org/abs/2611.05507) trains a tracker that accepts force commands and a planner that adjusts them online as the load changes. [RGB](https://arxiv.org/abs/2606.25123) adds a sampling-based feedback controller to a pretrained policy on a simulated G1.
- **Adapting to the load.** [SplitAdapter](https://arxiv.org/abs/2606.03297) freezes a box policy and adds learned load and dynamics encoders. [ReTone](https://arxiv.org/abs/2612.38709) adapts joint stiffness, damping and feedforward torque beneath frozen motion trackers. [AdaptManip](https://arxiv.org/abs/2602.14363) learns residual manipulation control on a base policy, with a recurrent object state estimator.
- **Grip force.** [FORGE](https://arxiv.org/abs/2611.17142) estimates wrist forces without wrist sensors and measures squeezing on a rigid box. [Han et al.](https://arxiv.org/abs/2405.20969) use force-sensing pads and a friction model to set the grip force of a NAO robot.

Here, estimates of mass, friction and slip feed a QP with friction and torque limits on top of a frozen box policy. It is compared with a tuned constant squeeze, the same rule without the QP, and a residual PPO policy on the same starts.

## Limitations

- Simulation only. Nothing here has run on a real robot.
- The method helps on one base policy and hurts on the other. One motion and one box shape each, flat ground.
- Almost nothing works above 1 kg at friction 0.35, above 3.5 kg at friction 0.5, or at 5 kg with friction 0.7.
- The estimator still confuses floor friction with mass a little: raising only the floor friction from 0.4 to 1.0 raised its estimate for a 2 kg box by 0.3 to 0.4 kg ([check](results/friction_check.csv)).
- Friction can probably be estimated this well only because simulated contact is clean.
- E was trained when hands and floor still shared one friction value. A [development check](results/check_e.csv) showed no loss of more than 3 points with separate values, so it was not retrained.
- D-total was tuned over nine margins, the other methods over five or six settings.
- On the cart task, the contact between box and cart uses the hand friction value.
- The added forces use the simulator's exact Jacobian and apply torques ideally.
- The timing of the grip phase is taken from the reference motion.
- The randomness between seeds is a small change of start pose and box position, the floor friction, and sensor noise. That noise is added only to the inputs of the estimator and of E; the base policy and the QP read joint states exactly.
- Success on the box task does not judge how gently the box is put down.
- The fall rule was changed during development: tilt alone no longer counts, because the robot bends far over to set down a heavy box.

**Earlier version.** The first version compared D with an untuned 30 N squeeze and used one friction value for hands and floor. Its results on seeds 10001 to 10050 are kept in [results/v1](results/v1). On the new test, D beats 30 N by 8.6 points, about twice its lead over the tuned squeeze.

## Run it

Windows, Python 3.11. The last two commands repeat the test (15,400 and 3,000 episodes, about 90 minutes on 4 CPU cores).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python setup_third_party.py
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\final_eval.py --task box --workers 4 --out results\rerun_box.csv
.venv\Scripts\python scripts\final_eval.py --task cart --workers 4 --out results\rerun_cart.csv
```

`scripts\make_results.py` rebuilds the tables, tests and figures from the saved test files.

## Credits

The two base policies, their reference motions and the robot model are **not mine**. They come from HAIC (*Humanoid Agile Object Interaction Control*, RSS 2026, [arXiv 2602.11758](https://arxiv.org/abs/2602.11758)) through [Cybercal/HOIC-baseline](https://github.com/Cybercal/HOIC-baseline); the training code is at [ldt29/HAIC](https://github.com/ldt29/HAIC). Neither repository has a licence file, so nothing from them is copied here: `setup_third_party.py` clones them at a fixed commit.

The code in this repository is under the [MIT licence](LICENSE).
