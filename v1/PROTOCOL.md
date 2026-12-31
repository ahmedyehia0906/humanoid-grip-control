# Protocol of the V1 comparison

Committed before the test layouts were run, together with the frozen settings (`settings.json`, `carries.jsonl`,
`models/v1_weigher.pt`). Changes after that point are listed at the end.

**Question.** A camera cannot see weight or hand friction. Does estimating both during the lift lead to better decisions
(far slot, near slot, put back) than one fixed weight limit?

**Data, all with different seeds**

| Seeds | Use |
|---|---|
| 500000+ | lifts that train the weighing network |
| 90000+ | pilot carries that fix where a put-down box lands |
| 100000+ | single carries that fit the carry model |
| 400000+ | simulated layouts that tune the simple rules (geometry only) |
| 1-999 | development layouts |
| 300000-300399 | test layouts, run once |

**Size.** 400 layouts per method. On 60 development layouts the 95% interval of *planner* minus *success limit* was 19
points to either side; 400 layouts should bring that to about 7.

**Task.** Three boxes that look the same, one near and two far slots. Weight 1.5-4.5 kg, hand friction 0.45-1.1, floor
friction 0.4-1.2, random positions. The robot walks, lifts, estimates, decides and carries. Every method gets the same
layouts, seeds and skills.

**Score per layout.** +1 for a box that stands within 20 cm of its slot at the end. -1 for a carry that fails: dropped,
fallen, misplaced, moved later or timed out. 0 for a box that is put back or was never lifted. A fall ends the layout.

**Methods**

1. *ignore load*: always carry, near or far slot first, whichever tuned better
2. *weight limits*: heaviest box allowed per kind of slot, tuned
3. *success limit*: lowest accepted chance of success from the carry model, at the real distance, tuned
4. *planner*: looks ahead to the boxes that are still to come
5. *planner, weight only*: the same without friction
6. *true values* and *true values, weight only*: the planner with a carry model fitted on, and fed with, the simulator's
   values. They are references, not strict upper bounds.

**Statistics.** Mean score difference over the same layouts, as a percentage of *true values*, with a 95% bootstrap
interval over whole layouts (10,000 resamples).

**Decisions**

- Primary: *planner* minus *weight limits*. Pass if it is at least 10 points and the interval is above zero.
- Only if that passes: *planner* minus *success limit*. Supported if the interval is above 5 points, rejected if it is
  below 5, otherwise undecided.
- Friction: *true values* minus *true values, weight only*. The idea is wrong if the interval is below 5 points, supported
  if it is above 5, otherwise undecided.

**Not used:** a slip detector. It would change the outcomes that the carry model was fitted on.

**Known simplification.** A fall ends a layout, but the planner does not model that. Every method pays for it.

## Changes after the test was run

None to the skills, settings, rules, layouts or statistics. Only the film, the figure, the control panel's view and this
guide changed. The analysis of the first, second and third box in the README was not planned and is exploratory.

**Added after a review.** The code scores a box that falls while being put back as -1. The text above gives 0 for "a box that is
put back" and does not mention a failed put-back. With 0 instead, *planner* minus *weight limits* is +8.6 points (-2.1 to +18.6)
in place of +6.8 (-5.1 to +17.7). The pass mark is missed either way.
