"""Numbers the video gives for "this world" (world 0), from its recorded hunts (replay_genXXXX.npz).

  python analysis/world0_replay_stats.py --replays data/world_000     (replays from the GitHub release)
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--replays", default=os.path.join("data", "world_000"))
d = ap.parse_args().replays
def frames(g):
    return np.load(os.path.join(d, f"replay_gen{g:04d}.npz"), allow_pickle=True)["frames"].astype(float)
# frames: (ticks, 46, 7). rows 0-39 prey [x, y, alive, in_bush, calling, sprint, energy]; rows 40-45 hunters [x, y, alive, in_bush, handling, sprint, energy]

print("Hunter sprinting while the nearest living animal is more than 8 units away")
for g in (25, 1199):
    F = frames(g); P, H = F[:, :40], F[:, 40:]; ticks = far_t = starts = far_s = 0
    for t in range(1, len(F)):
        alive = P[t, :, 2] > 0.5
        if not alive.any():
            continue
        for i in range(6):
            if H[t, i, 5] < 0.5:
                continue
            far = np.hypot(*(P[t, alive, :2] - H[t, i, :2]).T).min() > 8
            ticks += 1; far_t += far
            if H[t - 1, i, 5] < 0.5:
                starts += 1; far_s += far
    print(f"  generation {g:4d}: {far_t / ticks:.0%} of sprint steps, {far_s / starts:.0%} of sprint starts")

print("Hunters inside bushes when no living animal is within 20 units (share of that time)")
for g in (0, 1199):
    F = frames(g); P, H = F[:, :40], F[:, 40:]; n = b = 0
    for t in range(len(F)):
        alive = P[t, :, 2] > 0.5
        for i in range(6):
            if not (alive & (np.hypot(*(P[t, :, :2] - H[t, i, :2]).T) < 20)).any():
                n += 1; b += H[t, i, 3] > 0.5
    print(f"  generation {g:4d}: {b / max(n, 1):.0%}")
