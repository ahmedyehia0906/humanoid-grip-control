# Protocol of the arm test

Committed before the test seeds were run. Development and tuning used seeds 1 to 24 only.

**Setting.** One box in front of the robot (2 to 3.5 kg, hand friction 0.6 to 1.1), carried 3.5 m. The frozen lift is the same for
every arm hold; only the arms' motors and the way they hold the box change, from the end of the lift to the put-down.
Seeds 700000 to 700059, run once. V1's test layouts (300000 to 300399) are not touched.

**Outcome.** *Arrived*: the box is still in the arms at the put-down point and the robot stands. Pairs by seed, over boxes that
were lifted. Difference in points, 95% bootstrap over seeds, exact McNemar test.

**Main questions** (Holm correction over the three)

1. Do realistic motors break V1's stiff hold? V1 stiff, realistic motors with 5 ms command delay, against V1's ideal motors.
2. Does the two-contact hold keep as many centred boxes as V1? 60 pairs can show a collapse, not equality.
3. Does it keep more boxes whose contents slide?

Everything else is secondary: motor effort, delays of 0, 20 and 60 ms, off-centre and forward loads, box width.
The old test (8 ms delay on the whole torque) is repeated to show what the wrong place for the delay does.

## Changes after the plan was committed

The first run of the test had a bug: after a box was lost in the first second, the realistic motor values stayed in the scene, so
later lifts in the same process were not the same for every hold. The bug was fixed, a test was added (`tests/test_arms.py`), and
the whole test was run again with the same seeds and settings. Nothing was retuned. Tuning had been done with the bug present.
