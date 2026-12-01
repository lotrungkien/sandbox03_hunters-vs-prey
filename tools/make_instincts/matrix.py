"""Hand-written strategies against each other: does the game have a ladder of counter-moves?"""
import sys, numpy as np, hunt
from multiprocessing import Pool

def unit(vx, vy):
    n = np.hypot(vx, vy) + 1e-9
    return vx / n, vy / n

def prey_policy(name, x):
    gx, gy = unit(x[:, 17], x[:, 18]); hv = x[:, 5] > 0
    hx, hy = x[:, 3], x[:, 4]; hd = np.hypot(hx, hy)
    fx, fy = unit(-hx, -hy)
    vx, vy = gx.copy(), gy.copy(); spr = np.full(len(x), -1.0); call = np.full(len(x), -1.0)
    near = x[:, 5] > 0.5
    if name == "naive":
        pass
    if name in ("open", "open_herd"):
        ox, oy = unit(x[:, 23], x[:, 24]); vx, vy = ox, oy
    if name in ("flee", "alert", "herd", "open", "open_herd"):
        vx, vy = np.where(hv, fx, vx), np.where(hv, fy, vy); spr = np.where(near, 1, -1)
    if name in ("herd", "open_herd"):
        cx, cy = unit(x[:, 12], x[:, 13]); has = x[:, 14] > 0
        w = np.where(hv, 0.35, 0.6)
        vx = np.where(has, vx + w * cx, vx); vy = np.where(has, vy + w * cy, vy)
    if name == "alert":
        call = np.where(hv, 1, -1)
    if name == "bush":
        bx, by = unit(x[:, 15], x[:, 16])
        vx, vy = np.where(hv, bx, vx), np.where(hv, by, vy); spr = np.where(near, 1, -1)
        inb = x[:, 2] > 0
        vx = np.where(hv & inb, 0, vx); vy = np.where(hv & inb, 0, vy)
    return np.stack([vx, vy, spr, call], 1)

def hunt_policy(name, x):
    tv = x[:, 6] > 0; tx, ty = x[:, 4], x[:, 5 - 0]  # target vector at cols 4,5
    tx, ty = x[:, 4], x[:, 5]; td = np.hypot(tx, ty)
    ux, uy = unit(tx, ty)
    rng = np.random.default_rng()
    wx, wy = unit(rng.normal(size=len(x)), rng.normal(size=len(x)))
    vx, vy = np.where(tv, ux, wx), np.where(tv, uy, wy)
    spr = np.where(x[:, 6] > 0.7, 1, -1)
    if name == "ambush":
        # sit in the bush that is closest to a grass patch: go to the grass, then to the nearest bush, then wait
        gx_, gy_ = x[:, 19], x[:, 20]; gd = np.hypot(gx_, gy_)
        bx, by = unit(x[:, 14], x[:, 15]); inb = x[:, 2] > 0
        gux, guy = unit(gx_, gy_)
        pass  # hunters do not know grass distance; ambush = wait in nearest bush
        vx = np.where(tv, ux, np.where(inb, 0, bx)); vy = np.where(tv, uy, np.where(inb, 0, by))
        spr = np.where(x[:, 6] > 0.65, 1, -1)
    if name == "pack":
        hx, hy = unit(x[:, 11], x[:, 12]); hasn = x[:, 13] > 0
        vx = np.where(tv, ux + 0.3 * hx * hasn, np.where(hasn, hx, wx)); vy = np.where(tv, uy + 0.3 * hy * hasn, np.where(hasn, hy, wy))
    if name == "eavesdrop":
        cx, cy = unit(x[:, 17], x[:, 18]); heard = x[:, 16] > 0
        vx = np.where(tv, ux, np.where(heard, cx, wx)); vy = np.where(tv, uy, np.where(heard, cy, wy))
    return np.stack([vx, vy, spr], 1)

PREY = ["naive", "flee", "herd", "bush", "alert", "open", "open_herd"]
HUNT = ["chase", "ambush", "pack", "eavesdrop"]

def job(a):
    pp, hh, seed = a
    def fake_brain(G, x, ni, no):
        return prey_policy(pp, x) if ni == hunt.NI_P else hunt_policy(hh, x)
    hunt.brain = fake_brain
    p = dict(hunt.P)
    r = hunt.live(np.zeros((p["n_prey"], 1)), np.zeros((p["n_hunt"], 1)), seed, p)
    m = hunt.metrics(r["S"], p)
    return pp, hh, r["fit_h"].mean(), r["fit_p"].mean()

if __name__ == "__main__":
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = [(a, b, s) for a in PREY for b in HUNT for s in range(S)]
    with Pool() as pool:
        res = pool.map(job, jobs)
    import collections
    C = collections.defaultdict(list); St = collections.defaultdict(list)
    for a, b, c, st in res:
        C[(a, b)].append(c); St[(a, b)].append(st)
    print("hunter fitness / prey fitness   rows = prey strategy, cols = hunter strategy")
    print(f"{'':8}" + "".join(f"{h:>16}" for h in HUNT))
    for a in PREY:
        print(f"{a:8}" + "".join(f"{np.mean(C[(a, b)]):8.2f}/{np.mean(St[(a, b)]):5.2f}  " for b in HUNT))
