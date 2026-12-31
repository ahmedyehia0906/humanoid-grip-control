# Realistic arms: does V1's stiff hold survive, and what breaks a carry?

Simulation only. 60 boxes of 2 to 3.5 kg, hand friction 0.6 to 1.1, carried 3.5 m. Every hold gets the same lifted box.
Plan and main questions were committed first: [ARMS_PROTOCOL.md](ARMS_PROTOCOL.md).

**Correction.** An earlier test said that V1's hold fails with 8 ms of arm delay (8 of 8 runs). It delayed the complete torque, the
spring-damper loop included. The G1's low-level command carries target, stiffness, damping and extra torque for every motor, so that
loop runs at the motor and only the commands arrive late. (This follows from the command format; I found no statement by Unitree.)

## Result

*Arrived*, the outcome fixed in the plan, means that the box is still in the arms at the slot and the robot stands. It ignores how far the
box has tilted. *Delivered* means that it then stands within 20 cm of the slot.

| Load | Motors | Hold | Arrived of 60 | Delivered | Largest arm torque (RMS) | Heat (sum of torque²) |
|---|---|---|---|---|---|---|
| centred | ideal | V1 stiff | 46 | 34 | 23.2 Nm | 1964 |
| centred | realistic, commands 5 ms late | V1 stiff | 46 | 33 | 21.5 | 1714 |
| centred | realistic, commands 60 ms late | V1 stiff | 46 | 32 | 21.5 | 1714 |
| centred | old test, everything 8 ms late | V1 stiff | 13 | 11 | 22.2 | 1837 |
| centred | realistic, 5 ms | NVIDIA's arm gains, V1's effort | 41 | 37 | 21.4 | 1732 |
| centred | realistic, 5 ms | HAIC's own soft gains | 0 | 0 | 21.5 | 1578 |
| centred | realistic, 5 ms | two contacts | 36 | 29 | 17.0 | 1312 |
| centred | realistic, 5 ms | one contact | 26 | 15 | 14.2 | 752 |
| 5 cm to one side | realistic, 5 ms | V1 stiff / two contacts | 37 / 25 | 32 / 13 | 20.5 / 18.5 | 1700 / 1241 |
| 4 cm forward | realistic, 5 ms | V1 stiff / two contacts | 34 / 31 | 1 / 5 | 21.5 / 17.3 | 1700 / 1299 |
| contents slide | realistic, 5 ms | V1 stiff / two contacts | 29 / 35 | 21 / 24 | 20.3 / 18.1 | 1711 / 1230 |
| box 4 cm narrower | realistic, 5 ms | V1 stiff | 14 | 11 | 19.1 | 1649 |
| box 4 cm wider | realistic, 5 ms | V1 stiff | 45 | 44 | 22.4 | 1889 |

Main questions (pairs of boxes that were lifted, 95% bootstrap interval, exact McNemar, Holm over the three):

1. Realistic motors do not hurt V1's hold: 0.0 points (-5.2 to +5.2).
2. The two-contact hold is **worse** than V1 on centred boxes: -17.2 points (-27.6 to -8.6), Holm p 0.006. It needs 23% less heat.
3. On sliding contents more boxes arrive, +10.9 points (+3.6 to +20.0), but this does not pass the correction (p 0.031, Holm p 0.062),
   **and it is not an improvement:** 25 of its 35 arrived boxes were tilted by more than 20 degrees, against 3 of 29 for V1. If a box
   must also be tilted less than 20 degrees, the new hold is worse, -29.1 points (-41.8 to -18.2). This check was added later.

**The 60 ms row is weak evidence.** V1 holds with constant targets, so its commands hardly change during a carry and a late command can
hardly hurt. It does not show that a controller that reacts to the box would tolerate the delay.

With the weight forward, most boxes that arrive are lost at the put-down.

Secondary, in arrived boxes: against centred ones, V1's hold loses 32 points with sliding contents (19 to 45), 22 with the weight forward (11 to 35) and
16 with the weight to one side (5 to 26). A box 4 cm narrower reads 1.0 kg too light, one 4 cm wider 0.8 kg too heavy.

**The delay inside the motor** (added after the test). With 0.6 Nm of motor friction, V1's stiffness is stable up to 4 ms, the longest
tried (45 of 60). With 0.1 Nm it still holds at 2 ms (42 of 60) and loses every box at 4 ms. Neither number is measured on a G1.

## The two-contact hold

Each arm touches the box at the wrist, about 11 cm behind the box's centre, and at the hand, about 3 cm in front of it.
`tau = arm gravity + Σ Jᵀ (squeeze + share of the felt weight) + kp (q0 - q) - kd dq`, with NVIDIA's gains for the real G1.
The lever rule splits the weight between the two places, the felt friction sets the squeeze, and V1's effort fades out within 1 s.

## Motor model and where its numbers come from

| Part | Value | Source |
|---|---|---|
| Spring-damper loop | in the motor, 1 ms delay | inferred from the command format; delay assumed |
| Commands | 500 Hz, 0 to 60 ms late | assumed range; [pluto](https://github.com/siddarth09/pluto) reports 60 to 80 ms |
| Torque-speed limits, friction 0.6 Nm, rotor inertia | motors 5020 and 4010 | [OmniXtreme](https://arxiv.org/abs/2602.23843), Table IX |
| Delivered torque | 85 to 100% per joint | assumed; pluto reports 76 to 95% |
| Arm gains | 100, 100, 40, 40, 20, 20, 20 | NVIDIA GR00T whole-body control, G1 configuration |

## Limits

- Only the arms, and only between lift and put-down, use the realistic motors. Legs, lift and put-down are V1's ideal ones.
- Motor heat is only compared as torque². No temperature or continuous torque limit of the G1 was found.
- Rigid contact pads, no gear play. The sliding contents are one block on a slippery floor (friction 0.1).
- The two-contact hold was tuned on seeds 1 to 24 while a bug was present. The test itself was run twice for the same reason; the second run
  is the one shown (see the protocol).

    python v1/arm_test.py run data/v1/arms.jsonl --plan test --first-seed 700000 --seeds 60
    python v1/arm_test.py report v1/results/arms_test.jsonl
