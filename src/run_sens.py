"""Sensitivity of DDE-ACO to fitness weights beta (size) and gamma (complexity): seeds 1-10."""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, BUDGET, NTR, NVA

C = os.environ["CS_WORKDIR"] + "/.cache"
CONFIGS = [(0.01, 0.01), (0.10, 0.01), (0.04, 0.05)]   # (beta, gamma); default (0.04, 0.01) is in the main runs


def main(pre):
    tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl")
    fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
    out = C + f"/sens_{pre}.jsonl"
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["beta"], r["gamma"], r["seed"]))
    for seed in range(1, 11):
        s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
        mi = mutual_info_classif(s[fs].values, s.y.values, random_state=seed)
        for b, g in CONFIGS:
            if (b, g, seed) in done:
                continue
            alpha = 1 - b - g
            P = fsopt.Problem(s[fs].values, s.y.values, v[fs].values, v.y.values, mi,
                              alpha=alpha, beta=b, gamma=g, budget=BUDGET, seed=seed)
            fsopt.run_hybrid(P, np.random.default_rng(seed))
            with open(out, "a") as f:
                f.write(json.dumps(dict(beta=b, gamma=g, seed=seed, mask=[int(x) for x in P.best[1]])) + "\n")
        print(pre, "sens seed", seed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
