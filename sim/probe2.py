"""Read the brains: put each agent in standard test situations and record what it does.
Gives one number per instinct per generation, so strategy eras can be seen directly."""
import numpy as np
import hunt2 as hunt

def unitdir(o):
    n = np.hypot(o[:, 0], o[:, 1]) + 1e-9
    return o[:, 0] / n, o[:, 1] / n, np.minimum(n, 1)

def prey_probes(G):
    n = len(G); base = np.zeros((n, hunt.NI_P)); base[:, 0] = 1; base[:, 1] = 0.7
    base[:, 18] = 1          # grass straight "up" (+y)
    out = {}
    def run(mod):
        x = base.copy(); mod(x); return hunt.brain(G, x, hunt.NI_P, hunt.NO_P)
    # hunter to the right (+x), 8 units away
    def hunter(x, c=0.6): x[:, 3] = 1; x[:, 5] = c
    o = run(hunter); ux, uy, mag = unitdir(o)
    out["flee"] = np.asarray(-ux, dtype=float)                     # +1 = runs straight away from the hunter
    out["sprint_near"] = np.asarray(o[:, 2] > 0, dtype=float)
    out["call_seen"] = np.asarray(o[:, 3] > 0.5, dtype=float)
    o0 = run(lambda x: None); out["call_calm"] = np.asarray(o0[:, 3] > 0.5, dtype=float)
    # hunter visible, bush to the left (-x): does it head for the bush?
    def hb(x): hunter(x); x[:, 15] = -1 if False else 0; x[:, 15] = 0; x[:, 16] = -1; x[:, 15] = -1; x[:, 16] = 0
    o = run(hb); ux, uy, _ = unitdir(o); out["to_bush_when_seen"] = np.asarray(-ux, dtype=float)   # left = bush direction
    # flock: no hunter, other prey centre to the left (-x)
    def fl(x): x[:, 12] = -0.5; x[:, 14] = 0.5
    o = run(fl); ux, uy, _ = unitdir(o); out["flock"] = np.asarray(-ux, dtype=float)
    # flock under threat: hunter above (+y), group centre to the left
    def flt(x): x[:, 3] = 0; x[:, 4] = 1; x[:, 5] = 0.6; x[:, 12] = -0.5; x[:, 14] = 0.5
    o = run(flt); ux, uy, _ = unitdir(o); out["flock_threat"] = np.asarray(-ux, dtype=float)
    # open meadow preference: nearest grass up, nearest open grass to the left
    def op(x): x[:, 23] = -1; x[:, 24] = 0
    o = run(op); ux, uy, _ = unitdir(o); out["to_open_grass"] = np.asarray(-ux, dtype=float)
    # stay inside a bush when a hunter is seen
    def ib(x): hunter(x); x[:, 2] = 1
    o = run(ib); _, _, mag = unitdir(o); out["freeze_in_bush"] = np.asarray(1 - mag, dtype=float)
    return out

def hunter_probes(G):
    n = len(G); base = np.zeros((n, hunt.NI_H)); base[:, 0] = 1; base[:, 1] = 0.6
    base[:, 19] = 0; base[:, 20] = 1   # grass up (+y)
    out = {}
    def run(mod):
        x = base.copy(); mod(x); return hunt.brain(G, x, hunt.NI_H, hunt.NO_H)
    def tgt(x, c=0.6): x[:, 4] = 1; x[:, 6] = c
    o = run(tgt); ux, uy, _ = unitdir(o); out["chase"] = np.asarray(ux, dtype=float)
    o = run(lambda x: tgt(x, 0.85)); out["sprint_close"] = np.asarray(o[:, 2] > 0, dtype=float)
    o = run(lambda x: tgt(x, 0.3)); out["sprint_far"] = np.asarray(o[:, 2] > 0, dtype=float)
    # no prey in sight, inside a bush: does it stay still (ambush)?
    def wait(x): x[:, 2] = 1
    o = run(wait); _, _, mag = unitdir(o); out["wait_in_bush"] = np.asarray(1 - mag, dtype=float)
    # no prey in sight, bush to the left: does it go to the bush?
    def gob(x): x[:, 14] = -1
    o = run(gob); ux, _, _ = unitdir(o); out["to_bush"] = np.asarray(-ux, dtype=float)
    # no prey, another hunter to the left: follow (pack)?
    def pk(x): x[:, 11] = -1; x[:, 13] = 0.5
    o = run(pk); ux, _, _ = unitdir(o); out["follow_hunter"] = np.asarray(-ux, dtype=float)
    # prey target up-right, another hunter to the left: does the partner pull it?
    # hears a call to the left, no prey seen: eavesdrop?
    def ev(x): x[:, 16] = 1; x[:, 17] = -1
    o = run(ev); ux, _, _ = unitdir(o); out["to_call"] = np.asarray(-ux, dtype=float)
    # prefers isolated prey? target with a crowd vs alone: chase strength difference
    o1 = run(lambda x: (tgt(x), x.__setitem__((slice(None), 7), 1.0))); o2 = run(lambda x: (tgt(x), x.__setitem__((slice(None), 7), 0.0)))
    out["avoid_crowd"] = np.asarray(unitdir(o2)[0] - unitdir(o1)[0], dtype=float)
    return out


def summarise(d):
    """population mean, and the share of individuals that clearly show the behaviour (> 0.5)"""
    out = {}
    for k, v in d.items():
        out[k] = round(float(np.mean(v)), 4)
        out[k + "_share"] = round(float(np.mean(v > 0.5)), 4)
    return out
