"""The signals a real robot could measure, as used by the estimator. No box or contact information."""
import numpy as np

from harness import ARMS

# One frame: arm positions, velocities, commanded torques, PD targets, gravity direction, gyro, motion phase.
FRAME = 14 * 4 + 3 + 3 + 1
# Sensor noise (standard deviations): rad, rad/s, Nm, none (targets are exact), gravity, rad/s, none.
NOISE = np.concatenate([np.full(14, .005), np.full(14, .1), np.full(14, .3), np.zeros(14),
                        np.full(3, .02), np.full(3, .05), [0]]).astype(np.float32)


def frame(env, k, out):
    """Noise-free frame at the start of control step k. The torque is the last one commanded."""
    d = env.d
    gravity = -d.xmat[env.pelvis].reshape(3, 3)[2]  # world "down" in the pelvis frame, what an IMU gives
    return np.concatenate([d.qpos[7:36][ARMS], d.qvel[6:35][ARMS], d.ctrl[ARMS], out.target_dof_pos[ARMS],
                           gravity, d.qvel[3:6], [k / env.steps]]).astype(np.float32)
