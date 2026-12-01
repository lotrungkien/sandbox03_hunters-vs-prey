"""Starting instincts: copy simple hand-written behaviour into the neural brains (behaviour cloning).
Prey start knowing how to walk to grass; hunters start knowing how to walk to prey they can see.
Nothing else: no fleeing, no hiding, no calls, no teamwork."""
import numpy as np, hunt, matrix

def collect(seeds=6):
    X_p, X_h = [], []
    orig = hunt.brain
    def rec(G, x, ni, no):
        (X_p if ni == hunt.NI_P else X_h).append(x.copy())
        # a mix of naive and random moves so states are varied
        return matrix.prey_policy("naive", x) if ni == hunt.NI_P else matrix.hunt_policy("chase", x)
    hunt.brain = rec
    p = dict(hunt.P)
    for s in range(seeds):
        hunt.live(np.zeros((p["n_prey"], 1)), np.zeros((p["n_hunt"], 1)), 900 + s, p)
    hunt.brain = orig
    return np.concatenate(X_p), np.concatenate(X_h)

def fit(X, Y, ni, no, steps=3000, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.3, (ni, hunt.NH)); b1 = np.zeros(hunt.NH); W2 = rng.normal(0, 0.3, (hunt.NH, no)); b2 = np.zeros(no)
    m = [np.zeros_like(a) for a in (W1, b1, W2, b2)]; v = [np.zeros_like(a) for a in (W1, b1, W2, b2)]
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), 512); x, y = X[idx], Y[idx]
        h = np.tanh(x @ W1 + b1); o = h @ W2 + b2
        go = (o - y) / len(x)
        gW2 = h.T @ go; gb2 = go.sum(0); gh = go @ W2.T * (1 - h ** 2); gW1 = x.T @ gh; gb1 = gh.sum(0)
        for i, (a, g) in enumerate(zip((W1, b1, W2, b2), (gW1, gb1, gW2, gb2))):
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
            a -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    o = np.tanh(X @ W1 + b1) @ W2 + b2
    return np.concatenate([W1.ravel(), b1, W2.ravel(), b2, np.zeros(ni * no)]), float(np.mean((o - Y) ** 2))

if __name__ == "__main__":
    Xp, Xh = collect()
    Yp = matrix.prey_policy("naive", Xp); Yh = np.stack([matrix.hunt_policy("chase", Xh[i:i + 1])[0] for i in range(0)]) if False else None
    # hunter wander direction is random in the hand policy; teach "go to visible prey, else keep walking ahead"
    Yh = matrix.hunt_policy("chase", Xh); nt = Xh[:, 6] == 0
    gx, gy = matrix.unit(Xh[:, 19], Xh[:, 20]); Yh[nt, 0] = gx[nt]; Yh[nt, 1] = gy[nt]   # no prey in sight: walk to grass
    gp, ep = fit(Xp, Yp, hunt.NI_P, hunt.NO_P)
    gh, eh = fit(Xh, Yh, hunt.NI_H, hunt.NO_H)
    np.savez("instincts.npz", prey=gp, hunter=gh)
    print("samples", len(Xp), len(Xh), "mse prey", round(ep, 4), "mse hunter", round(eh, 4))
