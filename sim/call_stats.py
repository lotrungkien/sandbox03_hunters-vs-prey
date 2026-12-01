"""Calling statistics (the "mismatch" part of the video), measured on fresh hunts of saved brains.

  python call_stats.py --results results --gens 200,1199 --worlds 0-31

For every animal and every step it records: in a bush or in the open, distance to the nearest hunter,
calling or quiet, and whether it was caught within the next 20 steps. Needs the genomes in results/."""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import hunt2

H_ = 20
def one(args):
    root, w, g, arena = args
    d = os.path.join(root, f"world_{w:03d}"); p = dict(hunt2.P); A = p["arenas"]
    Gp = np.load(os.path.join(d, f"genomes_gen{g:04d}.npz"))["Gp"]; Gh = np.load(os.path.join(d, f"genomes_gen{g:04d}.npz"))["Gh"]
    r = np.random.default_rng([7000 + w, 99])
    gp = Gp[r.permutation(len(Gp))].reshape(A, p["n_prey"], -1); gh = Gh[r.permutation(len(Gh))].reshape(A, p["n_hunt"], -1)
    res = hunt2.live(gp, gh, (7000 + w) * 1000 + 99, p, record_arena=arena)
    F = res["frames"].astype(float); P, H = F[:, :40], F[:, 40:]
    caught = {e[3]: e[0] for e in res["events"] if e[1] == "catch"}
    c = np.zeros((2, 2, 2))            # [band: open 0-3 / bush 5-8][calling][caught]
    rate = np.zeros((2, 2))            # [open / bush][calling steps, all steps]
    for t in range(len(F) - H_):
        for j in range(40):
            if P[t, j, 2] < 0.5:
                continue
            inb = P[t, j, 3] > 0.5; call = P[t, j, 4] > 0.5
            rate[int(inb)] += (call, 1)
            dist = np.hypot(*(H[t, :, :2] - P[t, j, :2]).T).min()
            band = 0 if (not inb and dist <= 3) else 1 if (inb and 5 <= dist <= 8) else None
            if band is not None:
                c[band, int(call), int(t < caught.get(j, 10 ** 9) <= t + H_)] += 1
    return g, c, rate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--gens", default="200,1199"); ap.add_argument("--worlds", default="0-31")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    lo, _, hi = a.worlds.partition("-"); worlds = range(int(lo), int(hi or lo) + 1); gens = [int(g) for g in a.gens.split(",")]
    jobs = [(a.results, w, g, ar) for g in gens for w in worlds for ar in range(hunt2.P["arenas"])]
    tot = {g: [np.zeros((2, 2, 2)), np.zeros((2, 2))] for g in gens}
    with Pool(a.workers) as pool:
        for g, c, rate in pool.imap_unordered(one, jobs):
            tot[g][0] += c; tot[g][1] += rate
    for g in gens:
        c, rate = tot[g]
        f = lambda b, k: c[b, k, 1] / max(c[b, k].sum(), 1)
        print(f"generation {g}  ({len(worlds)} worlds, caught within {H_} steps)")
        print(f"  open, hunter 0-3 away : callers {f(0, 1):.0%} (n={int(c[0, 1].sum())})  quiet {f(0, 0):.0%} (n={int(c[0, 0].sum())})")
        print(f"  bush, hunter 5-8 away : callers {f(1, 1):.0%} (n={int(c[1, 1].sum())})  quiet {f(1, 0):.0%} (n={int(c[1, 0].sum())})")
        ro, rb = rate[0, 0] / max(rate[0, 1], 1), rate[1, 0] / max(rate[1, 1], 1)
        print(f"  calling rate: open {ro:.1%}, in bush {rb:.1%}, ratio bush/open = {rb / max(ro, 1e-9):.2f}")
