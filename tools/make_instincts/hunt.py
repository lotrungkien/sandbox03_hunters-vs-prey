"""Sandbox 03 - Hunters & Prey: two species co-evolve (genetic algorithm, small neural brains).

Map: open grassland with grass patches (prey food) and bushes (hide inside: invisible beyond 3 units).
Prey: graze, flee, sprint (stamina), can call out (reveals itself far away, but a prey that calls while
       watching the hunter is hard to surprise). Crowds confuse hunters.
Hunters: chase, sprint (short stamina), hide in bushes to ambush, gain from hunting in packs
       (a nearby hunter raises the catch chance and gets half a meal)."""
import argparse, json, os, time, zipfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor

P = dict(
    n_prey=40, n_hunt=6, islands=16, T=500, world=100.0,
    see=20.0, bush_see=3.0, call_range=30.0,
    n_bush=8, bush_r=6.0, n_grass=16, grass_r=4.0, grass_regrow=0.01, graze=0.05,
    prey_speed=0.8, prey_sprint=1.35, hunt_speed=0.8, hunt_sprint=1.5, bush_slow=0.6,
    prey_stamina_use=0.04, hunt_stamina_use=0.06, stamina_regen=0.01,
    prey_burn=0.0022, hunt_burn=0.003, meal=0.5,
    reach=1.6, base_catch=0.45, crowd_r=4.0, crowd_k=0.8, pack_r=6.0, pack_k=1.0, alert_mult=0.5,
    handling=25, pounce_ticks=4, pounce_mult=1.5, open_rich=2.5, instincts=1, init_noise=0.05,
    elite=2, sigma=0.12, mut_rate=0.3, migrate_every=10,
)
NI_P, NO_P = 25, 4      # prey: inputs / outputs (vx, vy, sprint, call)
NI_H, NO_H = 22, 3      # hunter: inputs / outputs (vx, vy, sprint)
NH = 16

def nw(ni, no):
    return ni * NH + NH + NH * no + no + ni * no     # hidden layer + direct "reflex" links input->output

def brain(G, x, ni, no):
    a = ni * NH; b = a + NH; c = b + NH * no; d = c + no
    W1 = G[:, :a].reshape(-1, ni, NH); b1 = G[:, a:b]; W2 = G[:, b:c].reshape(-1, NH, no); b2 = G[:, c:d]
    Ws = G[:, d:].reshape(-1, ni, no)
    h = np.tanh(np.einsum("ni,nih->nh", x, W1) + b1)
    # linear outputs (no saturation) plus direct reflexes, so small mutations always change behaviour
    return np.einsum("nh,nho->no", h, W2) + b2 + np.einsum("ni,nio->no", x, Ws)

def vec(dx, dy, scale, ok):
    return np.where(ok, np.clip(dx / scale, -1, 1), 0.0), np.where(ok, np.clip(dy / scale, -1, 1), 0.0)

def masked_argmin(d, m):
    dd = np.where(m, d, np.inf)
    j = dd.argmin(1)
    return j, np.isfinite(dd[np.arange(len(d)), j])

def live(Gp, Gh, seed, p, record=False):
    rng = np.random.default_rng(seed)
    N, M, W, T = p["n_prey"], p["n_hunt"], p["world"], p["T"]
    bx, by = rng.uniform(10, W - 10, p["n_bush"]), rng.uniform(10, W - 10, p["n_bush"])
    gx, gy = [], []
    while len(gx) < p["n_grass"]:          # grass grows in the open, never inside a bush
        x0, y0 = rng.uniform(8, W - 8, 2)
        dmin = np.hypot(bx - x0, by - y0).min()
        edge = p["bush_r"] + p["grass_r"]
        want_edge = len(gx) % 2 == 0
        if (want_edge and edge < dmin < edge + 4) or (not want_edge and dmin > edge + 15):
            gx.append(x0); gy.append(y0)
    gx, gy = np.array(gx), np.array(gy)
    g_open = np.arange(p["n_grass"]) % 2 == 1     # odd patches are far from any bush
    grass = np.ones(p["n_grass"])
    px, py = rng.uniform(5, W - 5, N), rng.uniform(5, W - 5, N)
    hx, hy = rng.uniform(5, W - 5, M), rng.uniform(5, W - 5, M)
    pe, he = np.full(N, 0.7), np.full(M, 0.7)
    ps, hs = np.ones(N), np.ones(M)
    palive, halive = np.ones(N, bool), np.ones(M, bool)
    hand = np.zeros(M)
    since_bush = np.full(M, 99)
    calling = np.zeros(N, bool)
    alive_t, eaten = np.zeros(N), np.zeros(N)
    catches, assists = np.zeros(M), np.zeros(M)
    S = {k: 0.0 for k in ["prey_ticks", "prey_bush", "prey_nn", "prey_crowd", "prey_call", "prey_sprint",
                          "hunt_ticks", "hunt_bush", "hunt_nn", "hunt_sprint", "catch", "catch_crowd",
                          "catch_pack", "catch_from_bush", "graze_open", "graze_edge", "catch_alert_fail", "attempts", "starved"]}
    frames, events = [], []
    ar_n, ar_m = np.arange(N), np.arange(M)
    for t in range(T):
        # ---- geometry
        pin = (np.hypot(px[:, None] - bx, py[:, None] - by) < p["bush_r"]).any(1)
        hin = (np.hypot(hx[:, None] - bx, hy[:, None] - by) < p["bush_r"]).any(1)
        dhp = np.hypot(hx[:, None] - px[None], hy[:, None] - py[None])          # M x N
        dpp = np.hypot(px[:, None] - px[None], py[:, None] - py[None]); np.fill_diagonal(dpp, np.inf)
        dhh = np.hypot(hx[:, None] - hx[None], hy[:, None] - hy[None]); np.fill_diagonal(dhh, np.inf)
        dpp[:, ~palive] = np.inf; dhh[:, ~halive] = np.inf
        # who sees whom
        h_sees = palive[None] & halive[:, None] & (((dhp <= p["see"]) & (~pin[None] | (dhp <= p["bush_see"])))
                                                  | (calling[None] & (dhp <= p["call_range"])))
        p_sees = (palive[:, None] & halive[None] & (dhp.T <= p["see"]) & (~hin[None] | (dhp.T <= p["bush_see"])))
        crowd = ((dpp <= p["crowd_r"]) & palive[None]).sum(1)                    # other prey close by
        # ---- prey senses
        dph = np.where(p_sees, dhp.T, np.inf)
        o = np.argsort(dph, 1)[:, :2]
        d1 = dph[ar_n, o[:, 0]]; d2 = dph[ar_n, o[:, 1]]
        v1, v2 = np.isfinite(d1), np.isfinite(d2)
        a1 = vec(hx[o[:, 0]] - px, hy[o[:, 0]] - py, p["see"], v1)
        a2 = vec(hx[o[:, 1]] - px, hy[o[:, 1]] - py, p["see"], v2)
        vis_p = dpp <= p["see"]
        nn, okn = masked_argmin(dpp, vis_p)
        a3 = vec(px[nn] - px, py[nn] - py, p["see"], okn)
        cnt = vis_p.sum(1)
        cx = np.where(cnt > 0, (vis_p * px[None]).sum(1) / np.maximum(cnt, 1) - px, 0)
        cy = np.where(cnt > 0, (vis_p * py[None]).sum(1) / np.maximum(cnt, 1) - py, 0)
        db = np.hypot(px[:, None] - bx, py[:, None] - by); jb = db.argmin(1)
        ab = vec(bx[jb] - px, by[jb] - py, 50, np.ones(N, bool))
        dg = np.hypot(px[:, None] - gx, py[:, None] - gy) / (grass[None] + 0.1); jg = dg.argmin(1)
        ag = vec(gx[jg] - px, gy[jg] - py, 50, np.ones(N, bool))
        dgo = np.where(g_open[None], np.hypot(px[:, None] - gx, py[:, None] - gy), np.inf); jgo = dgo.argmin(1)
        ago = vec(gx[jgo] - px, gy[jgo] - py, 50, np.ones(N, bool))
        heard = calling[None] & (dpp <= p["call_range"])
        jc, okc = masked_argmin(dpp, heard)
        ac = vec(px[jc] - px, py[jc] - py, p["call_range"], okc)
        xp = np.stack([np.ones(N), pe, pin, *a1, v1, *a2, v2, *a3, okn, cx / p["see"], cy / p["see"], np.minimum(cnt, 10) / 10,
                       *ab, *ag, grass[jg], okc, *ac, *ago], 1)
        # ---- hunter senses
        dhv = np.where(h_sees, dhp, np.inf)
        tj = dhv.argmin(1); tv = np.isfinite(dhv[ar_m, tj])
        at = vec(px[tj] - hx, py[tj] - hy, p["see"], tv)
        tcrowd = np.where(tv, np.minimum(crowd[tj], 5) / 5, 0)
        hc = h_sees.sum(1)
        hcx = np.where(hc > 0, (h_sees * px[None]).sum(1) / np.maximum(hc, 1) - hx, 0)
        hcy = np.where(hc > 0, (h_sees * py[None]).sum(1) / np.maximum(hc, 1) - hy, 0)
        nh, okh = masked_argmin(dhh, dhh <= p["see"] * 1.5)
        ah = vec(hx[nh] - hx, hy[nh] - hy, p["see"] * 1.5, okh)
        dbh = np.hypot(hx[:, None] - bx, hy[:, None] - by); jbh = dbh.argmin(1)
        abh = vec(bx[jbh] - hx, by[jbh] - hy, 50, np.ones(M, bool))
        hheard = calling[None] & (dhp <= p["call_range"])
        jhc, okhc = masked_argmin(dhp, hheard)
        ahc = vec(px[jhc] - hx, py[jhc] - hy, p["call_range"], okhc)
        dgh = np.hypot(hx[:, None] - gx, hy[:, None] - gy); jgh = dgh.argmin(1)
        agh = vec(gx[jgh] - hx, gy[jgh] - hy, 50, np.ones(M, bool))
        xh = np.stack([np.ones(M), he, hin, hand > 0, *at, tv, tcrowd, hcx / p["see"], hcy / p["see"], np.minimum(hc, 10) / 10,
                       *ah, okh, *abh, okhc, *ahc, *agh, grass[jgh]], 1)
        watch, watch_ok = o[:, 0], v1                           # the hunter each prey is watching
        # ---- decide
        op = brain(Gp, xp, NI_P, NO_P); oh = brain(Gh, xh, NI_H, NO_H)
        calling = palive & (op[:, 3] > 0.5)
        spr_p = palive & (op[:, 2] > 0) & (ps > 0.05)
        spr_h = halive & (oh[:, 2] > 0) & (hs > 0.05) & (hand <= 0)
        # ---- move
        def step(x, y, o, spr, base, sprint, inb, alive, extra=1.0):
            n = np.hypot(o[:, 0], o[:, 1]) + 1e-9
            mag = np.minimum(n, 1.0)
            sp = np.where(spr, sprint, base * mag) * np.where(inb, p["bush_slow"], 1.0) * extra * alive
            x2 = np.clip(x + o[:, 0] / n * sp, 0, W); y2 = np.clip(y + o[:, 1] / n * sp, 0, W)
            return x2, y2
        px, py = step(px, py, op, spr_p, p["prey_speed"], p["prey_sprint"], pin, palive)
        since_bush = np.where(hin, 0, since_bush + 1)
        pounce = spr_h & (since_bush <= p["pounce_ticks"])
        hx, hy = step(hx, hy, oh, spr_h, p["hunt_speed"], p["hunt_sprint"], hin & ~pounce, halive,
                      np.where(hand > 0, 0.4, 1.0) * np.where(pounce, p["pounce_mult"], 1.0))
        ps = np.clip(ps - spr_p * p["prey_stamina_use"] + ~spr_p * p["stamina_regen"], 0, 1)
        hs = np.clip(hs - spr_h * p["hunt_stamina_use"] + ~spr_h * p["stamina_regen"], 0, 1)
        # ---- graze
        dgr = np.hypot(px[:, None] - gx, py[:, None] - gy) < p["grass_r"]
        on = dgr & palive[:, None]
        k_on = on.sum(0)
        bite = np.where(k_on > 0, np.minimum(grass, p["graze"] * k_on) / np.maximum(k_on, 1), 0)
        gain = (on * bite[None]).sum(1)
        S["graze_open"] += (on & g_open[None]).sum(); S["graze_edge"] += (on & ~g_open[None]).sum()
        grass = np.clip(grass - bite * k_on + p["grass_regrow"] * np.where(g_open, p["open_rich"], 1.0), 0, 1)
        pe = np.clip(pe + gain * 2 - p["prey_burn"] - spr_p * 0.003, 0, 1); eaten += gain
        he = np.clip(he - p["hunt_burn"] - spr_h * 0.002, 0, 1)
        # ---- hunt
        hand -= 1
        dhp = np.hypot(hx[:, None] - px[None], hy[:, None] - py[None])
        dpp2 = np.hypot(px[:, None] - px[None], py[:, None] - py[None])
        for i in rng.permutation(M):
            if not halive[i] or hand[i] > 0:
                continue
            cand = palive & (dhp[i] <= p["reach"]) & (~pin | (dhp[i] <= p["bush_see"]))
            if not cand.any():
                continue
            j = np.where(cand)[0][dhp[i, cand].argmin()]
            cr = int(((dpp2[j] <= p["crowd_r"]) & palive).sum()) - 1
            pack = int((halive & (np.hypot(hx - px[j], hy - py[j]) <= p["pack_r"])).sum()) - 1
            alert = calling[j] and watch_ok[j] and watch[j] == i     # a call only deters the hunter it is aimed at
            pc = p["base_catch"] * (1 + p["pack_k"] * pack) / (1 + p["crowd_k"] * cr) * (p["alert_mult"] if alert else 1.0)
            S["attempts"] += 1
            if rng.random() < min(pc, 0.95):
                palive[j] = False
                catches[i] += 1; he[i] = min(1.0, he[i] + p["meal"]); hand[i] = p["handling"]
                helpers = np.where(halive & (np.hypot(hx - px[j], hy - py[j]) <= p["pack_r"]))[0]
                helpers = helpers[helpers != i]
                assists[helpers] += 1; he[helpers] = np.minimum(1.0, he[helpers] + p["meal"] / 2)
                S["catch"] += 1; S["catch_crowd"] += cr; S["catch_pack"] += pack > 0; S["catch_from_bush"] += since_bush[i] <= p["pounce_ticks"] + 2
                if record:
                    events.append([t, "catch", int(i), int(j), int(cr), int(pack)])
            else:
                hand[i] = 3     # a failed lunge costs a moment
                S["catch_alert_fail"] += alert
                if record:
                    events.append([t, "miss", int(i), int(j), int(cr), int(pack)])
        # ---- starve
        st = palive & (pe <= 0)
        S["starved"] += st.sum(); palive &= ~st
        halive &= he > 0
        # ---- stats
        na, ma = palive.sum(), halive.sum()
        alive_t += palive
        if na:
            S["prey_ticks"] += na; S["prey_bush"] += (pin & palive).sum(); S["prey_call"] += calling.sum()
            S["prey_sprint"] += spr_p.sum()
            nnd = np.where(np.isfinite(dpp.min(1)), dpp.min(1), 50)
            S["prey_nn"] += np.minimum(nnd, 50)[palive].sum(); S["prey_crowd"] += crowd[palive].sum()
        if ma:
            S["hunt_ticks"] += ma; S["hunt_bush"] += (hin & halive).sum(); S["hunt_sprint"] += spr_h.sum()
            hn = np.where(np.isfinite(dhh.min(1)), dhh.min(1), 100)
            S["hunt_nn"] += np.minimum(hn, 100)[halive].sum()
        if record:
            frames.append(np.concatenate([np.stack([px, py, palive, pin, calling, spr_p, pe], 1),
                                          np.stack([hx, hy, halive, hin, hand > 0, spr_h, he], 1)]).astype(np.float32))
        if not palive.any():
            break
    fit_p = alive_t / T + 0.5 * eaten
    fit_h = catches + 0.5 * assists + 0.2 * halive
    out = dict(fit_p=fit_p, fit_h=fit_h, S=S, prey_left=int(palive.sum()))
    if record:
        out.update(frames=np.array(frames), events=events, bushes=np.stack([bx, by], 1), grass=np.stack([gx, gy], 1))
    return out

def metrics(S, p):
    pt, ht, c = max(S["prey_ticks"], 1), max(S["hunt_ticks"], 1), max(S["catch"], 1)
    return dict(
        catches=S["catch"] / p["n_hunt"], prey_survive=S["prey_ticks"] / (p["n_prey"] * p["T"]),
        prey_bush=S["prey_bush"] / pt, prey_nn=S["prey_nn"] / pt, prey_crowd=S["prey_crowd"] / pt,
        prey_call=S["prey_call"] / pt, prey_sprint=S["prey_sprint"] / pt, starved=S["starved"] / p["n_prey"],
        hunt_bush=S["hunt_bush"] / ht, hunt_nn=S["hunt_nn"] / ht, hunt_sprint=S["hunt_sprint"] / ht,
        catch_crowd=S["catch_crowd"] / c, catch_pack=S["catch_pack"] / c, catch_from_bush=S["catch_from_bush"] / c,
        success=S["catch"] / max(S["attempts"], 1),
        graze_open=S["graze_open"] / max(S["graze_open"] + S["graze_edge"], 1))

def _job(a):
    Gp, Gh, seed, rec, p = a
    return live(Gp, Gh, seed, p, rec)

def reproduce(G, fit, rng, p):
    n = len(G); e = p["elite"]; order = np.argsort(-fit)
    a, b = rng.integers(0, n, (2, n - e))
    par = np.concatenate([order[:e], np.where(fit[a] >= fit[b], a, b)])
    kids = G[par].copy()
    m = rng.random(kids[e:].shape) < p["mut_rate"]
    kids[e:] += rng.normal(0, p["sigma"], kids[e:].shape) * m
    return kids, par

def run_world(world, gens, ex, out, rec_gens, p, seed):
    rng = np.random.default_rng(seed)
    I = p["islands"]
    if p.get("instincts"):     # start from simple cloned instincts (prey: go to grass; hunter: go to prey / grass)
        ins = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "instincts.npz"))
        Gp = ins["prey"][None, None] + rng.normal(0, p["init_noise"], (I, p["n_prey"], nw(NI_P, NO_P)))
        Gh = ins["hunter"][None, None] + rng.normal(0, p["init_noise"], (I, p["n_hunt"], nw(NI_H, NO_H)))
    else:
        Gp = rng.normal(0, 0.5, (I, p["n_prey"], nw(NI_P, NO_P)))
        Gh = rng.normal(0, 0.5, (I, p["n_hunt"], nw(NI_H, NO_H)))
    os.makedirs(out, exist_ok=True)
    hist, t0 = [], time.time()
    for g in range(gens):
        jobs = [(Gp[k], Gh[k], seed * 10_000_000 + g * 100 + k, (g in rec_gens and k == 0), p) for k in range(I)]
        res = list(ex.map(_job, jobs)) if ex else [_job(j) for j in jobs]
        isl = [{k2: round(float(v), 4) for k2, v in metrics(r["S"], p).items()} for r in res]
        hist.append(dict(gen=g, mean={k2: round(float(np.mean([m[k2] for m in isl])), 4) for k2 in isl[0]}, islands=isl))
        if g in rec_gens:
            r = res[0]
            np.savez_compressed(os.path.join(out, f"replay_gen{g:04d}.npz"), frames=r["frames"], bushes=r["bushes"],
                                grass=r["grass"], events=np.array(json.dumps(r["events"])))
        if g % 25 == 0 or g == gens - 1:
            np.savez_compressed(os.path.join(out, f"genomes_gen{g:04d}.npz"), Gp=Gp.astype(np.float32), Gh=Gh.astype(np.float32))
        for k, r in enumerate(res):
            Gp[k], _ = reproduce(Gp[k], r["fit_p"], rng, p)
            Gh[k], _ = reproduce(Gh[k], r["fit_h"], rng, p)
        if p["migrate_every"] and g % p["migrate_every"] == p["migrate_every"] - 1:
            for k in range(I):
                Gp[(k + 1) % I, rng.integers(p["n_prey"])] = Gp[k, rng.integers(p["n_prey"])]
                Gh[(k + 1) % I, rng.integers(p["n_hunt"])] = Gh[k, rng.integers(p["n_hunt"])]
        if g % 25 == 0 or g == gens - 1:
            m = hist[-1]["mean"]; el = time.time() - t0
            print(f"world {world:03d} gen {g:4d} | {el:5.0f}s ~{el / (g + 1) * (gens - g - 1) / 60:4.1f}m left | catch {m['catches']:.2f} "
                  f"succ {m['success']:.2f} | prey bush {m['prey_bush']:.2f} nn {m['prey_nn']:.1f} crowd {m['prey_crowd']:.1f} "
                  f"call {m['prey_call']:.2f} | hunt bush {m['hunt_bush']:.2f} nn {m['hunt_nn']:.1f} pack {m['catch_pack']:.2f} "
                  f"ambush {m['catch_from_bush']:.2f} | open {m['graze_open']:.2f} starve {m['starved']:.2f}", flush=True)
    json.dump(dict(params=p, history=hist), open(os.path.join(out, "history.json"), "w"))
    return hist

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--islands", type=int, default=P["islands"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", default="", help="override params, e.g. n_hunt=12,base_catch=0.6")
    a = ap.parse_args()
    p = dict(P); p["islands"] = a.islands
    for kv in filter(None, a.set.split(",")):
        k, v = kv.split("="); p[k] = type(P[k])(float(v)) if not isinstance(P[k], int) else int(float(v))
    rec = {0, 25, a.gens - 1} | set(range(50, a.gens, 50))
    ex = ProcessPoolExecutor(min(a.workers, a.islands)) if a.workers > 1 else None
    for w in range(a.start, a.start + a.worlds):
        run_world(w, a.gens, ex, os.path.join(a.out, f"world_{w:03d}"), rec, p, seed=5000 + w)
