"""Recompute the 32-world numbers shown in the video from the per-world summaries.

  python analysis/video_numbers.py                 # uses data/summary (shipped with the repo)
  python analysis/video_numbers.py --root results  # or your own run of sim/hunt2.py
"""
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), "..", "data", "summary"))
root = ap.parse_args().root
W = sorted(glob.glob(os.path.join(root, "world_*")))
print(f"{len(W)} worlds in {root}\n")

# 1. same-generation score: prey caught per hunt (of 40) when both sides come from the same generation
C = np.array([[g["mean"]["catches"] * 6 for g in json.load(open(os.path.join(w, "history.json")))["history"]] for w in W])
print("Same-generation score (caught of 40, mean of all worlds)")
for g in (0, 25, 50, 100, 200, 300, 400, 800, 1199):
    print(f"  generation {g:4d}: {C[:, g].mean():5.1f}")
P = json.load(open(os.path.join(W[0], "history.json")))["params"]
print(f"  hunts simulated: {len(W)} worlds x {C.shape[1]} generations x {P['arenas']} arenas x {P['episodes']} episodes"
      f" = {len(W) * C.shape[1] * P['arenas'] * P['episodes']:,}\n")

# 2. hunters sprinting from far away (probe: share of hunters whose brain sprints when the nearest prey is far)
probes = [json.load(open(os.path.join(w, "probes.json"))) for w in W]
S = np.array([[p["hunt"]["sprint_far_share"] for p in pr] for pr in probes]); gens_p = [p["gen"] for p in probes[0]]
peak = S.max(1) > 0.8
crash = [s.max() > 0.8 and s[s.argmax():].min() < 0.2 for s in S]
print(f"Long-range sprinting: peaked above 80% in {peak.sum()} worlds; of those, later fell below 20% in {sum(crash)}\n")

# 3. time-travel tournament: rows = prey generation, columns = hunter generation, value = caught per hunt (of 40)
TT = []; tg = None
for w in W:
    t = json.load(open(os.path.join(w, "time_travel.json"))); TT.append(np.array(t["kills_per_arena"])); tg = t["prey_gens"]
TT = np.array(TT); M = TT.mean(0); i100 = tg.index(100)
print("Time travel (mean of all worlds, caught of 40)")
print(f"  hunters 1199 vs herd 0    : {M[0, -1]:.1f}")
print(f"  hunters 0    vs herd 1199 : {M[-1, 0]:.1f}")
print(f"  hunters 100  vs herd 1199 : {M[-1, i100]:.1f}   (the Sprinters vs the future herd)")
print(f"  hunters 100  vs herd 0    : {M[0, i100]:.1f}")
print(f"  hunters 1199 vs herd 1199 : {M[-1, -1]:.1f}")
lost = sum(t[-1, i100] < t[-1, 0] for t in TT); worst = sum(t[-1, i100] == t[-1].min() for t in TT)
print(f"  worlds where gen 100 lost to gen 0 vs the final herd: {lost} / {len(W)}")
print(f"  worlds where gen 100 was the worst of the {len(tg)} generations tested: {worst} / {len(W)}")
print(f"  diagonal (same generation): {np.round(np.diag(M), 1).tolist()}\n")

# 4. long-range sprinting vs result against the final herd
xs, ys = [], []
for wi in range(len(W)):
    for k, g in enumerate(tg):
        if g in gens_p:
            xs.append(S[wi, gens_p.index(g)]); ys.append(TT[wi, -1, k])
print(f"Correlation, long-range sprinting vs caught against the final herd: r = {np.corrcoef(xs, ys)[0, 1]:.2f} (n = {len(xs)})")
