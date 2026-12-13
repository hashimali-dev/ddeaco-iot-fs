"""Run all wrapper optimisers for one dataset, 30 seeds, equal budget. Resumable."""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt

C = os.environ["CS_WORKDIR"] + "/.cache"
BUDGET, NTR, NVA, SEEDS = 600, 4000, 2000, range(1, 31)


def strat_sub(d, n, seed, minc=60):
    r = np.random.default_rng(seed); parts = []
    share = d.y.value_counts(normalize=True)
    for k, g in d.groupby("y"):
        m = min(len(g), max(minc, int(round(share[k] * n))))
        parts.append(g.sample(m, random_state=int(r.integers(1e9))))
    return pd.concat(parts)


def main(pre):
    tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl")
    fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
    out = C + f"/runs_{pre}.jsonl"
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line); done.add((r["algo"], r["seed"]))
    algos = dict(fsopt.ALGOS)
    algos["DDE-ACO (no cost term)"] = fsopt.run_hybrid
    if os.environ.get("ALGOS"):
        keep = os.environ["ALGOS"].split(",")
        algos = {k: v for k, v in algos.items() if k in keep}
    seeds = list(SEEDS)[::-1] if os.environ.get("RUN_REVERSE") else list(SEEDS)
    for seed in seeds:
        s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
        mi = mutual_info_classif(s[fs].values, s.y.values, random_state=seed)
        for name, fn in algos.items():
            if (name, seed) in done:
                continue
            if os.environ.get("RUN_REVERSE") and os.path.exists(out):   # re-check: another worker may have done it
                if any(json.loads(l)["algo"] == name and json.loads(l)["seed"] == seed for l in open(out)):
                    continue
            g = 0.0 if name == "DDE-ACO (no cost term)" else 0.01
            P = fsopt.Problem(s[fs].values, s.y.values, v[fs].values, v.y.values, mi,
                              gamma=g, budget=BUDGET, seed=seed)
            t = time.time(); fn(P, np.random.default_rng(seed)); wall = time.time() - t
            rec = dict(algo=name, seed=seed, fit=float(P.best[0]),
                       mask=[int(b) for b in P.best[1]], k=int(P.best[1].sum()),
                       evals=P.n_eval, wall=wall,
                       trace=[float(P.trace[min(i, len(P.trace) - 1)]) for i in range(0, BUDGET, 20)])
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        print(pre, "seed", seed, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
