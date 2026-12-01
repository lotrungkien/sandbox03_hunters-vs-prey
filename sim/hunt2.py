"""Sandbox 03 v2 - Hunters & Prey, co-evolution (genetic algorithm, small neural brains).

v2 changes:
- One gene pool per species per world (640 prey, 96 hunters). Every generation they are shuffled into
  16 arenas (40 prey + 6 hunters each), twice, so luck matters less and inventions do not get lost by chance.
- All 32 arenas of a generation run as one vectorised batch (much faster).
- No open-ended loops anywhere; each world checkpoints every 50 generations and resumes after a crash;
  a failing world is logged and skipped instead of stopping the run.

Map: open grassland with grass patches (prey food) and bushes (inside a bush you are invisible beyond 3 units).
Prey: graze, flee, sprint (stamina), can call out (heard far away, but a prey calling at the hunter it watches
      is hard to surprise). Crowds confuse hunters.
Hunters: chase, sprint (short stamina), burst out of bushes (pounce), hunt in packs (a nearby hunter raises the
      catch chance and gets half a meal)."""
import argparse, json, os, sys, time, traceback, zipfile
import numpy as np

P = dict(
    n_prey=40, n_hunt=6, arenas=16, episodes=2, T=500, world=100.0,
    see=20.0, bush_see=3.0, call_range=30.0,
    n_bush=8, bush_r=6.0, n_grass=16, grass_r=4.0, grass_regrow=0.01, graze=0.05, open_rich=2.5,
    prey_speed=0.8, prey_sprint=1.35, hunt_speed=0.8, hunt_sprint=1.5, bush_slow=0.6,
    prey_stamina_use=0.04, hunt_stamina_use=0.06, stamina_regen=0.01,
    prey_burn=0.0022, hunt_burn=0.003, meal=0.5,
    reach=1.6, base_catch=0.45, crowd_r=4.0, crowd_k=0.8, pack_r=6.0, pack_k=1.0, alert_mult=0.5,
    handling=25, pounce_ticks=4, pounce_mult=1.5,
    elite=4, tour=3, sigma=0.15, mut_rate=0.1, init_noise=0.05,
)
NI_P, NO_P = 25, 4      # prey: inputs / outputs (vx, vy, sprint, call)
NI_H, NO_H = 22, 3      # hunter: inputs / outputs (vx, vy, sprint)
NH = 16
HERE = os.path.dirname(os.path.abspath(__file__))

def nw(ni, no):
    return ni * NH + NH + NH * no + no + ni * no     # hidden layer + direct "reflex" links input->output

def brain(G, x, ni, no):
    a = ni * NH; b = a + NH; c = b + NH * no; d = c + no
    W1 = G[:, :a].reshape(-1, ni, NH); b1 = G[:, a:b]; W2 = G[:, b:c].reshape(-1, NH, no); b2 = G[:, c:d]
    Ws = G[:, d:].reshape(-1, ni, no)
    x3 = x[:, None, :].astype(G.dtype)
    h = np.tanh(np.matmul(x3, W1)[:, 0] + b1)
    return np.matmul(h[:, None, :], W2)[:, 0] + b2 + np.matmul(x3, Ws)[:, 0]

def unit(dx, dy, ok):
    n = np.hypot(dx, dy) + 1e-9
    return np.where(ok, dx / n, 0.0), np.where(ok, dy / n, 0.0)

def close(d, scale, ok):
    return np.where(ok, np.clip(1 - d / scale, 0, 1), 0.0)

def tk(a, idx):
    """a[b, idx[b, i]] for a of shape (B, K) and idx (B, n)"""
    return np.take_along_axis(a, idx, 1)

def margmin(d, m):
    dd = np.where(m, d, np.inf)
    j = dd.argmin(-1)
    dj = np.take_along_axis(dd, j[..., None], -1)[..., 0]
    return j, np.isfinite(dj), dj

def make_map(rng, p):
    """bushes and grass for one arena; every loop has a hard limit"""
    W = p["world"]
    bx, by = rng.uniform(10, W - 10, p["n_bush"]), rng.uniform(10, W - 10, p["n_bush"])
    edge = p["bush_r"] + p["grass_r"]
    gx, gy = np.zeros(p["n_grass"]), np.zeros(p["n_grass"])
    for g in range(p["n_grass"]):
        want_edge = g % 2 == 0
        cand = rng.uniform(8, W - 8, (400, 2))
        dmin = np.hypot(cand[:, :1] - bx, cand[:, 1:] - by).min(1)
        ok = (dmin > edge) & (dmin < edge + 4) if want_edge else dmin > edge + 15
        if ok.any():
            k = np.argmax(ok)
        elif want_edge:          # closest to the ideal ring around a bush
            k = np.argmin(np.abs(dmin - (edge + 2)))
        else:                    # the most open spot found
            k = np.argmax(dmin)
        gx[g], gy[g] = cand[k]
    return bx, by, gx, gy

def live(Gp, Gh, seed, p, record_arena=-1):
    """Gp: (B, N, nwP) prey genomes per arena, Gh: (B, M, nwH). Runs all B arenas together."""
    rng = np.random.default_rng(seed)
    B, N, M, W, T = len(Gp), Gp.shape[1], Gh.shape[1], p["world"], p["T"]
    maps = [make_map(rng, p) for _ in range(B)]
    bx, by, gx, gy = (np.stack([m[i] for m in maps]) for i in range(4))
    g_open = (np.arange(p["n_grass"]) % 2 == 1)[None]
    grass = np.ones((B, p["n_grass"]))
    px, py = rng.uniform(5, W - 5, (B, N)), rng.uniform(5, W - 5, (B, N))
    hx, hy = rng.uniform(5, W - 5, (B, M)), rng.uniform(5, W - 5, (B, M))
    pe, he = np.full((B, N), 0.7), np.full((B, M), 0.7)
    ps, hs = np.ones((B, N)), np.ones((B, M))
    palive, halive = np.ones((B, N), bool), np.ones((B, M), bool)
    hand = np.zeros((B, M)); since_bush = np.full((B, M), 99)
    calling = np.zeros((B, N), bool)
    alive_t, eaten = np.zeros((B, N)), np.zeros((B, N))
    catches, assists = np.zeros((B, M)), np.zeros((B, M))
    GP = Gp.reshape(B * N, -1); GH = Gh.reshape(B * M, -1)
    S = {k: 0.0 for k in ["prey_ticks", "prey_bush", "prey_nn", "prey_crowd", "prey_call", "prey_sprint",
                          "hunt_ticks", "hunt_bush", "hunt_nn", "hunt_sprint", "catch", "catch_crowd",
                          "catch_pack", "catch_from_bush", "catch_alert_fail", "attempts", "starved",
                          "graze_open", "graze_edge"]}
    frames, events = [], []
    eyeN, eyeM = np.eye(N, dtype=bool)[None], np.eye(M, dtype=bool)[None]
    ar_m = np.arange(M)[None]
    for t in range(T):
        if not palive.any():
            break
        # ---- geometry
        pin = (np.hypot(px[:, :, None] - bx[:, None], py[:, :, None] - by[:, None]) < p["bush_r"]).any(2)
        hin = (np.hypot(hx[:, :, None] - bx[:, None], hy[:, :, None] - by[:, None]) < p["bush_r"]).any(2)
        dhp = np.hypot(hx[:, :, None] - px[:, None], hy[:, :, None] - py[:, None])            # B,M,N
        dpp = np.hypot(px[:, :, None] - px[:, None], py[:, :, None] - py[:, None])            # B,N,N
        dpp = np.where(eyeN | ~palive[:, None], np.inf, dpp)
        dhh = np.hypot(hx[:, :, None] - hx[:, None], hy[:, :, None] - hy[:, None])
        dhh = np.where(eyeM | ~halive[:, None], np.inf, dhh)
        h_sees = palive[:, None] & halive[:, :, None] & (((dhp <= p["see"]) & (~pin[:, None] | (dhp <= p["bush_see"])))
                                                         | (calling[:, None] & (dhp <= p["call_range"])))
        dph = dhp.transpose(0, 2, 1)                                                            # B,N,M
        p_sees = palive[:, :, None] & halive[:, None] & (dph <= p["see"]) & (~hin[:, None] | (dph <= p["bush_see"]))
        crowd = (dpp <= p["crowd_r"]).sum(2)
        # ---- prey senses
        dv = np.where(p_sees, dph, np.inf)
        o = np.argsort(dv, 2)[:, :, :2]
        d1 = np.take_along_axis(dv, o[:, :, :1], 2)[..., 0]; d2 = np.take_along_axis(dv, o[:, :, 1:2], 2)[..., 0]
        v1, v2 = np.isfinite(d1), np.isfinite(d2)
        h1x, h1y = tk(hx, o[:, :, 0]), tk(hy, o[:, :, 0]); h2x, h2y = tk(hx, o[:, :, 1]), tk(hy, o[:, :, 1])
        a1 = unit(h1x - px, h1y - py, v1); a2 = unit(h2x - px, h2y - py, v2)
        vis_p = dpp <= p["see"]
        nn, okn, dnn = margmin(dpp, vis_p)
        a3 = unit(tk(px, nn) - px, tk(py, nn) - py, okn)
        cnt = vis_p.sum(2)
        cx = np.where(cnt > 0, (vis_p * px[:, None]).sum(2) / np.maximum(cnt, 1) - px, 0)
        cy = np.where(cnt > 0, (vis_p * py[:, None]).sum(2) / np.maximum(cnt, 1) - py, 0)
        jb = np.hypot(px[:, :, None] - bx[:, None], py[:, :, None] - by[:, None]).argmin(2)
        ab = unit(tk(bx, jb) - px, tk(by, jb) - py, True)
        dgr = np.hypot(px[:, :, None] - gx[:, None], py[:, :, None] - gy[:, None])            # B,N,G
        jg = (dgr / (grass[:, None] + 0.1)).argmin(2)
        ag = unit(tk(gx, jg) - px, tk(gy, jg) - py, True)
        jgo = np.where(g_open[:, None], dgr, np.inf).argmin(2)
        ago = unit(tk(gx, jgo) - px, tk(gy, jgo) - py, True)
        heard = calling[:, None] & (dpp <= p["call_range"])
        jc, okc, _ = margmin(dpp, heard)
        ac = unit(tk(px, jc) - px, tk(py, jc) - py, okc)
        one = np.ones((B, N))
        xp = np.stack([one, pe, pin, *a1, close(d1, p["see"], v1), *a2, close(d2, p["see"], v2), *a3,
                       close(dnn, p["see"], okn), cx / p["see"], cy / p["see"], np.minimum(cnt, 10) / 10,
                       *ab, *ag, tk(grass, jg), okc, *ac, *ago], 2)
        watch, watch_ok = o[:, :, 0], v1
        # ---- hunter senses
        tj, tv, dt = margmin(dhp, h_sees)
        at = unit(tk(px, tj) - hx, tk(py, tj) - hy, tv)
        tcrowd = np.where(tv, np.minimum(tk(crowd, tj), 5) / 5, 0)
        hc = h_sees.sum(2)
        hcx = np.where(hc > 0, (h_sees * px[:, None]).sum(2) / np.maximum(hc, 1) - hx, 0)
        hcy = np.where(hc > 0, (h_sees * py[:, None]).sum(2) / np.maximum(hc, 1) - hy, 0)
        nh, okh, dnh = margmin(dhh, dhh <= p["see"] * 1.5)
        ah = unit(tk(hx, nh) - hx, tk(hy, nh) - hy, okh)
        jbh = np.hypot(hx[:, :, None] - bx[:, None], hy[:, :, None] - by[:, None]).argmin(2)
        abh = unit(tk(bx, jbh) - hx, tk(by, jbh) - hy, True)
        jhc, okhc, _ = margmin(dhp, calling[:, None] & (dhp <= p["call_range"]))
        ahc = unit(tk(px, jhc) - hx, tk(py, jhc) - hy, okhc)
        jgh = np.hypot(hx[:, :, None] - gx[:, None], hy[:, :, None] - gy[:, None]).argmin(2)
        agh = unit(tk(gx, jgh) - hx, tk(gy, jgh) - hy, True)
        xh = np.stack([np.ones((B, M)), he, hin, hand > 0, *at, close(dt, p["see"], tv), tcrowd, hcx / p["see"], hcy / p["see"],
                       np.minimum(hc, 10) / 10, *ah, close(dnh, p["see"] * 1.5, okh), *abh, okhc, *ahc, *agh, tk(grass, jgh)], 2)
        # ---- decide
        op = brain(GP, xp.reshape(B * N, -1), NI_P, NO_P).reshape(B, N, NO_P)
        oh = brain(GH, xh.reshape(B * M, -1), NI_H, NO_H).reshape(B, M, NO_H)
        calling = palive & (op[..., 3] > 0.5)
        spr_p = palive & (op[..., 2] > 0) & (ps > 0.05)
        spr_h = halive & (oh[..., 2] > 0) & (hs > 0.05) & (hand <= 0)
        # ---- move
        def step(x, y, o, spr, base, sprint, slow, alive, extra):
            n = np.hypot(o[..., 0], o[..., 1]) + 1e-9
            sp = np.where(spr, sprint, base * np.minimum(n, 1.0)) * np.where(slow, p["bush_slow"], 1.0) * extra * alive
            return np.clip(x + o[..., 0] / n * sp, 0, W), np.clip(y + o[..., 1] / n * sp, 0, W)
        px, py = step(px, py, op, spr_p, p["prey_speed"], p["prey_sprint"], pin, palive, 1.0)
        since_bush = np.where(hin, 0, since_bush + 1)
        pounce = spr_h & (since_bush <= p["pounce_ticks"])
        hx, hy = step(hx, hy, oh, spr_h, p["hunt_speed"], p["hunt_sprint"], hin & ~pounce, halive,
                      np.where(hand > 0, 0.4, 1.0) * np.where(pounce, p["pounce_mult"], 1.0))
        ps = np.clip(ps - spr_p * p["prey_stamina_use"] + ~spr_p * p["stamina_regen"], 0, 1)
        hs = np.clip(hs - spr_h * p["hunt_stamina_use"] + ~spr_h * p["stamina_regen"], 0, 1)
        # ---- graze
        on = (np.hypot(px[:, :, None] - gx[:, None], py[:, :, None] - gy[:, None]) < p["grass_r"]) & palive[:, :, None]
        k_on = on.sum(1)
        bite = np.where(k_on > 0, np.minimum(grass, p["graze"] * k_on) / np.maximum(k_on, 1), 0)
        gain = (on * bite[:, None]).sum(2)
        S["graze_open"] += (on & g_open[:, None]).sum(); S["graze_edge"] += (on & ~g_open[:, None]).sum()
        grass = np.clip(grass - bite * k_on + p["grass_regrow"] * np.where(g_open, p["open_rich"], 1.0), 0, 1)
        pe = np.clip(pe + gain * 2 - p["prey_burn"] - spr_p * 0.003, 0, 1); eaten += gain
        he = np.clip(he - p["hunt_burn"] - spr_h * 0.002, 0, 1)
        # ---- hunt (all hunters of all arenas at once)
        hand -= 1
        dhp = np.hypot(hx[:, :, None] - px[:, None], hy[:, :, None] - py[:, None])
        ready = halive & (hand <= 0)
        cand = ready[:, :, None] & palive[:, None] & (dhp <= p["reach"]) & (~pin[:, None] | (dhp <= p["bush_see"]))
        j, has, _ = margmin(dhp, cand)
        if has.any():
            dpp2 = np.hypot(px[:, :, None] - px[:, None], py[:, :, None] - py[:, None])
            cr = (tk(((dpp2 <= p["crowd_r"]) & palive[:, None]).sum(2), j) - 1).clip(0)
            Dj = np.take_along_axis(dhp.transpose(0, 2, 1), np.repeat(j[:, :, None], M, 2), 1)     # B,M(hunter i),M(other)
            near_j = (Dj <= p["pack_r"]) & halive[:, None]
            pack = near_j.sum(2) - 1
            alert = tk(calling, j) & tk(watch_ok, j) & (tk(watch, j) == ar_m)
            pc = p["base_catch"] * (1 + p["pack_k"] * pack) / (1 + p["crowd_k"] * cr) * np.where(alert, p["alert_mult"], 1.0)
            win = has & (rng.random((B, M)) < np.minimum(pc, 0.95))
            # two hunters landing on the same prey: a random one gets it
            if win.any():
                key = np.where(win, rng.random((B, M)), -1.0)
                bi, ii = np.nonzero(win)
                order = np.argsort(-key[bi, ii])
                code = bi[order] * N + j[bi[order], ii[order]]
                _, first = np.unique(code, return_index=True)
                keep = np.zeros_like(win); keep[bi[order][first], ii[order][first]] = True
                win = keep
            S["attempts"] += has.sum()
            fail = has & ~win
            hand = np.where(fail, 3, hand)
            S["catch_alert_fail"] += (fail & alert).sum()
            if win.any():
                wb, wi = np.nonzero(win); wj = j[wb, wi]
                palive[wb, wj] = False
                catches += win; he = np.where(win, np.minimum(1.0, he + p["meal"]), he); hand = np.where(win, p["handling"], hand)
                helpers = (win[:, :, None] & near_j & ~eyeM).sum(1)          # hunters near someone else's kill
                assists += helpers; he = np.minimum(1.0, he + helpers * p["meal"] / 2)
                S["catch"] += win.sum(); S["catch_crowd"] += cr[win].sum(); S["catch_pack"] += (pack[win] > 0).sum()
                S["catch_from_bush"] += (since_bush[win] <= p["pounce_ticks"] + 2).sum()
                if record_arena >= 0:
                    for b_, i_, j_ in zip(wb, wi, wj):
                        if b_ == record_arena:
                            events.append([t, "catch", int(i_), int(j_), int(cr[b_, i_]), int(pack[b_, i_])])
            if record_arena >= 0:
                for i_ in np.nonzero(fail[record_arena])[0]:
                    events.append([t, "miss", int(i_), int(j[record_arena, i_]), int(cr[record_arena, i_]), int(pack[record_arena, i_])])
        # ---- starve
        st = palive & (pe <= 0)
        S["starved"] += st.sum(); palive &= ~st
        halive &= he > 0
        # ---- stats
        alive_t += palive
        S["prey_ticks"] += palive.sum(); S["prey_bush"] += (pin & palive).sum(); S["prey_call"] += calling.sum()
        S["prey_sprint"] += spr_p.sum()
        S["prey_nn"] += np.minimum(np.where(np.isfinite(dnn), dnn, 50), 50)[palive].sum(); S["prey_crowd"] += crowd[palive].sum()
        S["hunt_ticks"] += halive.sum(); S["hunt_bush"] += (hin & halive).sum(); S["hunt_sprint"] += spr_h.sum()
        hn = np.where(np.isfinite(dhh.min(2)), dhh.min(2), 100)
        S["hunt_nn"] += np.minimum(hn, 100)[halive].sum()
        if record_arena >= 0:
            b_ = record_arena
            frames.append(np.concatenate([np.stack([px[b_], py[b_], palive[b_], pin[b_], calling[b_], spr_p[b_], pe[b_]], 1),
                                          np.stack([hx[b_], hy[b_], halive[b_], hin[b_], hand[b_] > 0, spr_h[b_], he[b_]], 1)]).astype(np.float32))
    fit_p = alive_t / T + 0.5 * eaten
    fit_h = catches + 0.5 * assists + 0.2 * halive
    out = dict(fit_p=fit_p, fit_h=fit_h, S={k: float(v) for k, v in S.items()})
    if record_arena >= 0:
        b_ = record_arena
        out.update(frames=np.array(frames), events=events, bushes=np.stack([bx[b_], by[b_]], 1), grass=np.stack([gx[b_], gy[b_]], 1))
    return out

def metrics(S, p, B):
    pt, ht, c = max(S["prey_ticks"], 1), max(S["hunt_ticks"], 1), max(S["catch"], 1)
    return dict(
        catches=S["catch"] / (p["n_hunt"] * B), prey_survive=S["prey_ticks"] / (p["n_prey"] * p["T"] * B),
        prey_bush=S["prey_bush"] / pt, prey_nn=S["prey_nn"] / pt, prey_crowd=S["prey_crowd"] / pt,
        prey_call=S["prey_call"] / pt, prey_sprint=S["prey_sprint"] / pt, starved=S["starved"] / (p["n_prey"] * B),
        hunt_bush=S["hunt_bush"] / ht, hunt_nn=S["hunt_nn"] / ht, hunt_sprint=S["hunt_sprint"] / ht,
        catch_crowd=S["catch_crowd"] / c, catch_pack=S["catch_pack"] / c, catch_from_bush=S["catch_from_bush"] / c,
        success=S["catch"] / max(S["attempts"], 1),
        graze_open=S["graze_open"] / max(S["graze_open"] + S["graze_edge"], 1))

def reproduce(G, fit, rng, p):
    n = len(G); e = p["elite"]; order = np.argsort(-fit)
    cand = rng.integers(0, n, (n - e, p["tour"]))
    win = cand[np.arange(n - e), fit[cand].argmax(1)]
    par = np.concatenate([order[:e], win])
    kids = G[par].copy()
    m = rng.random(kids[e:].shape) < p["mut_rate"]
    kids[e:] += (rng.normal(0, p["sigma"], kids[e:].shape) * m).astype(np.float32)
    return kids.astype(np.float32)

def assignment(seed, g, p):
    """who meets whom in generation g (deterministic, so any replay can be re-created from saved genomes)"""
    r = np.random.default_rng([seed, g, 7])
    A, E = p["arenas"], p["episodes"]
    return [r.permutation(A * p["n_prey"]) for _ in range(E)], [r.permutation(A * p["n_hunt"]) for _ in range(E)]

def generation(Gp, Gh, seed, g, p, record):
    A, E, N, M = p["arenas"], p["episodes"], p["n_prey"], p["n_hunt"]
    pp, hp = assignment(seed, g, p)
    gp = np.concatenate([Gp[pp[e]].reshape(A, N, -1) for e in range(E)])
    gh = np.concatenate([Gh[hp[e]].reshape(A, M, -1) for e in range(E)])
    r = live(gp, gh, seed * 100_000 + g, p, record_arena=0 if record else -1)
    fp, fh = np.zeros(len(Gp)), np.zeros(len(Gh))
    for e in range(E):
        fp[pp[e]] += r["fit_p"][e * A:(e + 1) * A].ravel()
        fh[hp[e]] += r["fit_h"][e * A:(e + 1) * A].ravel()
    return r, fp / E, fh / E

def run_world(world, gens, out, rec_gens, p, seed, log):
    import probe2
    os.makedirs(out, exist_ok=True)
    ck = os.path.join(out, "checkpoint.npz")
    rng = np.random.default_rng(seed)
    nP, nH = p["arenas"] * p["n_prey"], p["arenas"] * p["n_hunt"]
    ins = np.load(os.path.join(HERE, "instincts.npz"))
    Gp = (ins["prey"][None] + rng.normal(0, p["init_noise"], (nP, nw(NI_P, NO_P)))).astype(np.float32)
    Gh = (ins["hunter"][None] + rng.normal(0, p["init_noise"], (nH, nw(NI_H, NO_H)))).astype(np.float32)
    hist, probes, g0 = [], [], 0
    if os.path.exists(ck):                       # resume after a crash or a closed window
        z = np.load(ck, allow_pickle=True)
        Gp, Gh, g0 = z["Gp"], z["Gh"], int(z["gen"])
        rng.bit_generator.state = json.loads(str(z["rng"]))
        hist = json.loads(str(z["hist"])); probes = json.loads(str(z["probes"]))
        log(f"world {world:03d}: resuming at generation {g0}")
    t0 = time.time()
    for g in range(g0, gens):
        if g % 25 == 0 or g == gens - 1:
            np.savez_compressed(os.path.join(out, f"genomes_gen{g:04d}.npz"), Gp=Gp, Gh=Gh)
            probes.append(dict(gen=g, prey=probe2.summarise(probe2.prey_probes(Gp.astype(float))),
                               hunt=probe2.summarise(probe2.hunter_probes(Gh.astype(float)))))
        r, fp, fh = generation(Gp, Gh, seed, g, p, g in rec_gens)
        m = {k: round(float(v), 4) for k, v in metrics(r["S"], p, p["arenas"] * p["episodes"]).items()}
        m["fit_p_mean"] = round(float(fp.mean()), 4); m["fit_h_mean"] = round(float(fh.mean()), 4)
        hist.append(dict(gen=g, mean=m))
        if g in rec_gens:
            np.savez_compressed(os.path.join(out, f"replay_gen{g:04d}.npz"), frames=r["frames"].astype(np.float16),
                                bushes=r["bushes"], grass=r["grass"], events=np.array(json.dumps(r["events"])))
        Gp = reproduce(Gp, fp, rng, p); Gh = reproduce(Gh, fh, rng, p)
        if (g + 1) % 50 == 0 and g + 1 < gens:
            tmp = ck + ".tmp.npz"
            np.savez(tmp, Gp=Gp, Gh=Gh, gen=g + 1, rng=np.array(json.dumps(rng.bit_generator.state)),
                     hist=np.array(json.dumps(hist)), probes=np.array(json.dumps(probes)))
            os.replace(tmp, ck)
        if g % 50 == 0 or g == gens - 1:
            el = time.time() - t0; done = g - g0 + 1
            log(f"world {world:03d} gen {g:4d} | {el / 60:5.1f} min, ~{el / done * (gens - g - 1) / 60:5.1f} min left | "
                f"caught {m['catches'] * p['n_hunt']:.1f}/{p['n_prey']} | prey bush {m['prey_bush']:.2f} crowd {m['prey_crowd']:.1f} "
                f"call {m['prey_call']:.2f} | pack {m['catch_pack']:.2f} pounce {m['catch_from_bush']:.2f}")
    json.dump(dict(params=p, history=hist), open(os.path.join(out, "history.json"), "w"))
    log(f"world {world:03d}: time-travel tournament")
    time_travel(out, p, seed)
    json.dump(probes, open(os.path.join(out, "probes.json"), "w"))     # written last = world finished
    if os.path.exists(ck):
        os.remove(ck)

def time_travel(out, p, seed, step=100):
    """Tournament across time: prey from generation i against hunters from generation j.
    Shows whether each side really got better against the other (arms race) or just changed (cycles)."""
    gens = sorted(int(f[11:15]) for f in os.listdir(out) if f.startswith("genomes_gen"))
    pick = [g for g in gens if g % step == 0] + ([gens[-1]] if gens[-1] % step else [])
    G = {g: np.load(os.path.join(out, f"genomes_gen{g:04d}.npz")) for g in pick}
    q = dict(p); A = q["arenas"]
    kills = np.zeros((len(pick), len(pick)))
    for a_, gi in enumerate(pick):           # prey generation
        for b_, gj in enumerate(pick):       # hunter generation
            r = np.random.default_rng([seed, 99])
            gp = G[gi]["Gp"][r.permutation(len(G[gi]["Gp"]))].reshape(A, q["n_prey"], -1)
            gh = G[gj]["Gh"][r.permutation(len(G[gj]["Gh"]))].reshape(A, q["n_hunt"], -1)
            res = live(gp, gh, seed * 1000 + 99, q)          # same maps and luck for every pair
            kills[a_, b_] = res["S"]["catch"] / A
    json.dump(dict(prey_gens=pick, hunter_gens=pick, kills_per_arena=kills.round(3).tolist(),
                   note="rows: prey generation, columns: hunter generation, value: prey caught per arena (of 40)"),
              open(os.path.join(out, "time_travel.json"), "w"))

def _world_job(args):
    w, gens, out, rec, p = args
    d = os.path.join(out, f"world_{w:03d}")
    logf = os.path.join(out, "log.txt")
    def log(msg):
        print(msg, flush=True)
        try:
            with open(logf, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except OSError:
            pass            # the log file is only a convenience; never let it stop a world
    if os.path.exists(os.path.join(d, "probes.json")):
        log(f"world {w:03d}: already finished, skipped"); return w, "done"
    try:
        run_world(w, gens, d, rec, p, 7000 + w, log)
        return w, "ok"
    except Exception:
        log(f"world {w:03d} FAILED:\n" + traceback.format_exc())
        return w, "failed"

def pack(root):
    zp = os.path.join(root, "send_me.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for w in sorted(os.listdir(root)):
            d = os.path.join(root, w)
            if not (os.path.isdir(d) and w.startswith("world_")):
                continue
            for name in sorted(os.listdir(d)):
                if name in ("history.json", "probes.json", "time_travel.json") or name.startswith("replay_"):
                    z.write(os.path.join(d, name), f"{w}/{name}")
        for name in ("run_info.json", "log.txt"):
            if os.path.exists(os.path.join(root, name)):
                z.write(os.path.join(root, name), name)
    return zp

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=1200)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    ap.add_argument("--pack_only", action="store_true", help="just build send_me.zip from what is on disk")
    a = ap.parse_args()
    if a.pack_only:
        print(pack(a.out)); sys.exit()
    p = dict(P)
    os.makedirs(a.out, exist_ok=True)
    rec = {0, 10, 25, 50, a.gens - 1} | set(range(100, a.gens, 100))
    workers = max(1, min(a.workers, a.worlds, 61 if os.name == "nt" else 10 ** 6))   # one world per process
    worlds = list(range(a.start, a.start + a.worlds))
    t0 = time.time(); status = {}
    json.dump(dict(gens=a.gens, worlds=worlds, workers=workers, params=p), open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
    print(f"{len(worlds)} worlds x {a.gens} generations on {workers} processes")
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_world_job, (w, a.gens, a.out, rec, p)) for w in worlds]
        for f in as_completed(futs):
            try:
                w, s = f.result()
            except Exception as e:          # a worker process died (e.g. out of memory)
                w, s = -1, f"crashed: {e}"
            status[w] = s
            print(f"--- {len(status)}/{len(worlds)} worlds finished ({(time.time() - t0) / 60:.0f} min)", flush=True)
    info = dict(gens=a.gens, worlds=worlds, workers=workers, minutes=round((time.time() - t0) / 60, 1),
                status={str(k): v for k, v in status.items()}, params=p)
    json.dump(info, open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
    zp = pack(a.out)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Send this file back: {os.path.abspath(zp)}")
