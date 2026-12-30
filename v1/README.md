# V1: lift, learn, re-plan

A simulated Unitree G1 moves boxes that look identical. It learns how heavy and how slippery each box is by lifting it,
then decides where the box can safely go: a far slot, a near slot, or back on the floor.

RESULTS_PLACEHOLDER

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
  held-out ones.

## Run it

From the repository root, in the environment of the main README (Python 3.11):

```powershell
python setup_third_party.py                 # HAIC code and policy
python -m pip install scikit-learn viser
python v1/get_walker.py                     # NVIDIA's two walking policies
python v1/gui.py                            # then open http://localhost:8080
python v1/video.py media/v1.mp4 --seed 300000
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
python v1/experiment.py report data/v1/test.jsonl
```

The rules of the comparison were committed before the test was run: [PROTOCOL.md](PROTOCOL.md).

## Limits

- **Simulation only.** Box and robot positions come from the simulator, with 1 cm and 0.6 degrees of noise. There is no
  camera or map building yet.
- **The arms are held 10 times stiffer than HAIC's own gains.** In an earlier test this failed in 8 of 8 runs with 8 ms of
  arm delay, so it would not transfer to a real G1 as it is.
- **Slippery boxes often fail at the lift,** before the planner can help: 189 of 1,000 boxes in the carry data were never
  lifted.
- **Put-downs are fast.** The HAIC clip lowers the box at up to 2 m/s.
- **One box shape, flat floor, no stacking.** The carry model holds only for this grip, these gains and this box.
- The planner ignores that a fall ends a layout.
