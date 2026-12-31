# V1: lift, learn, re-plan

A simulated Unitree G1 moves boxes that look identical. It learns how heavy and how slippery each box is by lifting it,
then decides where the box can safely go: a far slot, a near slot, or back on the floor.

![Results](../media/v1_results.png)

*Left: single carries used to fit the carry model, with 95% intervals. Right: the test on unseen three-box layouts.*

## Result: the main claim did not pass

The pass mark was fixed before the test: the planner had to beat the best weight limits by at least 10 points, with a 95%
interval above zero. **It did not: +6.8 points, interval -5.1 to +17.7** (400 unseen layouts; 100 points is the score of
the planner with true values).

| Method | Score | Delivered | Failed |
|---|---|---|---|
| Ignore the load | 0.36 | 1.32 | 0.96 |
| Best weight limits | 0.79 | 1.22 | 0.43 |
| Best success limit | 0.87 | 1.26 | 0.40 |
| Planner, weight only | 0.85 | 1.30 | 0.45 |
| **Planner** | **0.85** | **1.30** | **0.45** |
| True values, weight only | 0.84 | 1.28 | 0.44 |
| True values | 0.89 | 1.30 | 0.41 |

Per layout of three boxes. Score is delivered boxes minus failures.

**How failures were counted.** A box that fell while being put back was scored -1, although the plan gives 0 for "a box that
is put back". Over all layouts this concerns 29 of the planner's 180 failures and 20 of the 174 of the weight limits. Scored
as 0, the main result is +8.6 points (-2.1 to +18.6). It misses the pass mark either way, and no other answer changes.

- **What holds:** estimating the load during the lift is worth a lot. The planner beats ignoring the load by 55 points
  (interval 41 to 70), entirely by avoiding failures; it delivers slightly fewer boxes (519 against 529). This was a secondary comparison.
- **Not shown:** that looking ahead helps. The simpler success limit scored about the same (planner -2.3 points, interval
  -13.4 to +7.6).
- **Undecided:** whether knowing friction improves decisions (+5.6 points with true values, interval -4.2 to +14.5).
  Friction clearly changes which boxes arrive, but that did not clearly turn into better decisions.

**A likely reason (found after the test, not yet tested).** The carry model learned from single carries. For the first
box of a layout it is right: 81% delivered, 79% predicted. For the second and third it is too optimistic: 72% and 69%
delivered, 82% and 79% predicted. (All seven methods pooled.) The next version should learn from carries inside full layouts, with new seeds for
fitting, development and test. The 400 layouts used here must not be used for scoring again.

`media/v1_demo.mp4` shows one layout picked because it illustrates the decisions. It is not typical evidence.

## How it works

| Layer | File | Method |
|---|---|---|
| Operator | `gui.py` | Browser panel: click boxes for the order, click a slot to assign it. The robot may still refuse. |
| Planner | `planner.py` | Finite-horizon dynamic program over the boxes still to come and the free slots |
| Carry model | `planner.py` | Logistic regression: chance of delivery from estimated weight, friction and expected carry time |
| Task loop | `task.py` | Go, lift and weigh, decide, carry or put back, check |
| Routes | `route.py` | A* on a 10 cm grid around the boxes on the floor |
| Skills | `robot.py` | Walk and dock, lift, carry, put down |
| Weighing | `weigh.py` | GRU on 1.6 s of arm and body signals during the lift |
| Scene | `scene.py` | Several boxes in the MuJoCo model of the main project |

**What is not from this project:** the box policy ([HAIC](https://haic-humanoid.github.io)) and the walking policy
([NVIDIA GR00T whole-body control](https://github.com/NVlabs/GR00T-WholeBodyControl)). Both stay frozen and neither is
included here.

### Two things that had to be solved to chain the policies

- **The lift must start where the stances agree.** The HAIC clip begins with the feet 41 cm apart and draws them in. After
  a walk they are already 25 cm apart. Lifting from step 0 then tilted the box, and 1 to 11 of 30 light boxes arrived,
  against 60 of 60 from the fixed start. Starting at step 40, from 53 cm away, fixes this.
- **Weighing needs lifts that follow a walk.** The estimator of the main project, trained on the fixed start, read about
  0.8 kg too high. The network here is trained on 2,002 walk-in lifts and is off by 0.06 kg and 0.015 friction on 354
  held-out ones. In the three-box test the error is larger for the second and third box: 0.08 to 0.09 kg.

## Run it

From the repository root, in the environment of the main README (Python 3.11):

```powershell
python setup_third_party.py                 # HAIC code and policy
python -m pip install scikit-learn viser
python v1/get_walker.py                     # NVIDIA's two walking policies
python v1/gui.py                            # then open http://localhost:8080
python v1/video.py media/v1.mp4 --seed 300063 --method "ignore load" planner
python -m pytest tests/test_v1.py
```

Everything runs on the CPU. To repeat the experiment:

```powershell
python v1/weigh.py collect data/v1/lifts.npz --lifts 3000 --workers 10
python v1/weigh.py train data/v1/lifts.npz
python v1/collect.py data/v1/pilot.jsonl --runs 200 --first-seed 90000
python v1/experiment.py offset data/v1/pilot.jsonl
python v1/collect.py data/v1/carries.jsonl --runs 1000 --first-seed 100000
python v1/experiment.py fit data/v1/carries.jsonl
python v1/experiment.py run data/v1/test.jsonl --first-seed 300000 --layouts 400
python v1/experiment.py report data/v1/test.jsonl   # or v1/results/test.jsonl, the recorded runs
```

The rules of the comparison were committed before the test was run: [PROTOCOL.md](PROTOCOL.md).

## Limits

- **Simulation only.** Box and robot positions come from the simulator, with 1 cm and 0.6 degrees of noise. There is no
  camera or map building yet. Box height, used to notice a lift or a drop, is exact.
- **Single runs do not repeat exactly on another computer.** The recorded runs were made on Windows. On Linux 22 of 160 repeated
  carries ended differently, while the totals agreed.
- **The arms are held 10 times stiffer than HAIC's own gains,** and one shoulder works at about 21.5 of 25 Nm, which a real motor
  probably cannot do for long. An earlier test that blamed 8 ms of delay put the delay in the wrong place: [ARMS.md](ARMS.md).
- **Slippery boxes often fail at the lift,** before the planner can help: 189 of 1,000 boxes in the carry data were never
  lifted.
- **Put-downs are fast.** The HAIC clip lowers the box at up to 2 m/s.
- **One box size with its weight in the middle, flat floor, no stacking.** Off-centre or sliding contents break many carries,
  and 4 cm of width shifts the weight reading by up to 1 kg ([ARMS.md](ARMS.md)). The carry model holds only for this grip, these gains and this box.
- The planner ignores that a fall ends a layout.
