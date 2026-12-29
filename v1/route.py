"""A* on a small grid, so the robot walks around boxes that stand on the floor."""
import heapq

import numpy as np

CELL = .1


def plan(start, goal, obstacles, holding=False, margin=2.):
    """Shortest path from start to goal (x, y). Closer than `keep` to a box is expensive, closer than `touch`
    is forbidden, except around the start. A held box needs more room: its front corners are 0.62 m from the pelvis.
    Returns the corner points after the start, or None if there is no way."""
    keep, touch = (.9, .55) if holding else (.6, .38)
    start, goal = np.asarray(start[:2], float), np.asarray(goal[:2], float)
    pts = np.array([start, goal, *[o[:2] for o in obstacles]])
    lo = pts.min(0) - margin
    shape = np.ceil((pts.max(0) + margin - lo) / CELL).astype(int) + 1
    xy = lo + CELL * np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1)
    cost = np.ones(shape)
    for o in obstacles:
        r = np.linalg.norm(xy - np.asarray(o[:2]), axis=-1)
        cost[r < keep] = np.maximum(cost[r < keep], 15.)
        cost[r < touch] = np.inf
    cost[np.linalg.norm(xy - start, axis=-1) < .3] = 1.
    cell = lambda p: tuple(np.round((p - lo) / CELL).astype(int))
    s, g = cell(start), cell(goal)
    best, parent, queue = {s: 0.}, {}, [(0., s)]
    while queue:
        _, c = heapq.heappop(queue)
        if c == g:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < shape[0] and 0 <= n[1] < shape[1]) or not np.isfinite(cost[n]):
                continue
            new = best[c] + np.hypot(dx, dy) * .5 * (cost[c] + cost[n])
            if new < best.get(n, np.inf) - 1e-9:
                best[n], parent[n] = new, c
                heapq.heappush(queue, (new + np.hypot(g[0] - n[0], g[1] - n[1]), n))
    if g not in best:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(parent[cells[-1]])
    path = [start] + [lo + CELL * np.array(c) for c in cells[::-1][1:-1]] + [goal]

    def line_cost(a, b):
        t = np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / (CELL / 2))))
        return np.mean([cost[cell(a + u * (b - a))] for u in t]) * np.linalg.norm(b - a)

    corners, i = [], 0  # pull the string tight: skip points while the straight line is not more expensive
    while i < len(path) - 1:
        along = np.cumsum([0.] + [line_cost(path[k], path[k + 1]) for k in range(i, len(path) - 1)])
        j = max(k for k in range(i + 1, len(path)) if k == i + 1 or line_cost(path[i], path[k]) <= along[k - i] + 1e-6)
        corners.append(path[j])
        i = j
    return corners


def walk_time(pose, corners, final_yaw, speed=.45, turn=.55, dock=2.):
    """Expected time [s] to follow the corners from pose (x, y, yaw) and line up with final_yaw."""
    p, yaw, t = np.asarray(pose[:2], float), pose[2], dock
    for c in corners:
        e = np.asarray(c) - p
        length = np.linalg.norm(e)
        if length > .3:
            heading = np.arctan2(e[1], e[0])
            t += length / speed + abs((heading - yaw + np.pi) % (2 * np.pi) - np.pi) / turn
            yaw = heading
        p = np.asarray(c)
    return float(t + abs((final_yaw - yaw + np.pi) % (2 * np.pi) - np.pi) / turn)
