"""Sandbox 03 - re-create the 'time travel' matches as replays for the 3D build.
Run from this folder after hunt2.py has produced results/ :  python make_matches.py --results results --worlds 0
Uses exactly the same setup as the time-travel tournament (same maps, same luck, only the brains differ)."""
import argparse, json, os, sys, time, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import hunt2

MATCHES = {"match1_h1199_vs_p0000": (0, 1199),     # (prey generation, hunter generation)
           "match2_h0000_vs_p1199": (1199, 0),
           "match3_h0100_vs_p1199": (1199, 100),
           "ref_h0100_vs_p0000":    (0, 100)}      # the Sprinters at their peak, for comparison shots

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--worlds", default="0")
    a = ap.parse_args()
    out = os.path.join(HERE, "matches_out"); os.makedirs(out, exist_ok=True)
    p = dict(hunt2.P); A = p["arenas"]; summary = {}
    for w in [int(s) for s in a.worlds.split(",")]:
        d = os.path.join(a.results, f"world_{w:03d}"); seed = 7000 + w
        for name, (gi, gj) in MATCHES.items():
            Gp = np.load(os.path.join(d, f"genomes_gen{gi:04d}.npz"))["Gp"]
            Gh = np.load(os.path.join(d, f"genomes_gen{gj:04d}.npz"))["Gh"]
            r = np.random.default_rng([seed, 99])                       # identical to time_travel()
            gp = Gp[r.permutation(len(Gp))].reshape(A, p["n_prey"], -1)
            gh = Gh[r.permutation(len(Gh))].reshape(A, p["n_hunt"], -1)
            per = []
            for arena in range(A):                                       # same run, recording each arena in turn
                t0 = time.time()
                res = hunt2.live(gp, gh, seed * 1000 + 99, p, record_arena=arena)
                ev = res["events"]; kills = sum(1 for e in ev if e[1] == "catch")
                f = os.path.join(out, f"world{w:03d}_{name}_arena{arena:02d}.npz")
                np.savez_compressed(f, frames=res["frames"].astype(np.float16), bushes=res["bushes"],
                                    grass=res["grass"], events=np.array(json.dumps(ev)))
                per.append(kills)
                print(f"world {w:03d} {name} arena {arena:2d}: {kills:2d}/40 caught  ({time.time() - t0:.1f}s)", flush=True)
            summary[f"world{w:03d}_{name}"] = dict(prey_gen=gi, hunter_gen=gj, caught_per_arena=per,
                                                   mean=round(float(np.mean(per)), 2))
            print(f"  -> mean {np.mean(per):.1f}/40", flush=True)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("\nDONE ->", out)

if __name__ == "__main__":
    main()
