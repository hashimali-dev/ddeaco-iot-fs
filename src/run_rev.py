"""Revision experiments: repeated outer splits, beta sweep (Pareto), full-validation fitness.
Usage: python run_rev.py <mode> <pre>
  mode = splits  -> outer splits 1..10 (seeds 101..110), wrapper seeds 1..3, DDE-ACO/GA/random search
  mode = beta    -> main split, seeds 1..10, DDE-ACO with beta in {0,0.01,0.1,0.2}
                    (beta = 0.04 reuses runs 1..10 of the main experiment)
  mode = fullval -> main split, seeds 1..10, DDE-ACO and GA with fitness on the full validation split
                    (the 2,000-record rows reuse runs 1..10 of the main experiment)
"""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, BUDGET, NTR, NVA

C = os.environ["CS_WORKDIR"] + "/.cache"
def run_random(P, rng):
    """Equal-budget null: uniformly random subsets (density ~U[0.2,0.8]) until the budget is spent."""
    while not P.done():
        P.f(rng.random(P.D) < rng.uniform(0.2, 0.8))
    return P.best


ALG = {"DDE-ACO": fsopt.run_hybrid, "GA": fsopt.run_ga, "Random search": run_random}


def outer_split(pre, j):
    """Re-split the leakage-controlled data of setting `pre` with outer seed j (60/20/20, stratified)."""
    path = C + f"/{pre}_o{j}_tr.pkl"
    if not os.path.exists(path):
        d = pd.concat([pd.read_pickle(C + f"/{pre}_{n}.pkl") for n in ("tr", "va", "te")])
        tr, te = train_test_split(d, test_size=0.2, stratify=d.y, random_state=100 + j)
        tr, va = train_test_split(tr, test_size=0.25, stratify=tr.y, random_state=100 + j)
        for n, x in [("tr", tr), ("va", va), ("te", te)]:
            x.to_pickle(C + f"/{pre}_o{j}_{n}.pkl")
    return [pd.read_pickle(C + f"/{pre}_o{j}_{n}.pkl") for n in ("tr", "va", "te")]


def done_set(out):
    s = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); s.add((r["algo"], r["seed"], r.get("split", 0), r.get("beta", 0.04)))
    return s


def run_one(name, fn, s, v, fs, seed, beta=0.04):
    mi = mutual_info_classif(s[fs].values, s.y.values, random_state=seed)
    P = fsopt.Problem(s[fs].values, s.y.values, v[fs].values, v.y.values, mi,
                      alpha=1 - beta - 0.01, beta=beta, gamma=0.01, budget=BUDGET, seed=seed)
    t = time.time(); fn(P, np.random.default_rng(seed)); wall = time.time() - t
    return dict(algo=name, seed=seed, fit=float(P.best[0]), mask=[int(b) for b in P.best[1]],
                k=int(P.best[1].sum()), evals=P.n_eval, wall=wall)


def main(mode, pre):
    out = C + f"/rev_{mode}_{pre}.jsonl"; done = done_set(out)
    if mode == "splits":
        for j in range(1, 11):
            tr, va, te = outer_split(pre, j)
            fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
            for seed in range(1, 4):
                s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
                for name, fn in ALG.items():
                    if (name, seed, j, 0.04) in done: continue
                    r = run_one(name, fn, s, v, fs, seed); r["split"] = j
                    open(out, "a").write(json.dumps(r) + "\n")
            print(pre, "split", j, flush=True)
    elif mode == "beta":
        tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl")
        fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
        for seed in range(1, 11):
            s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
            for b in (0.0, 0.01, 0.1, 0.2):
                if ("DDE-ACO", seed, 0, b) in done: continue
                r = run_one("DDE-ACO", fsopt.run_hybrid, s, v, fs, seed, beta=b); r["beta"] = b
                open(out, "a").write(json.dumps(r) + "\n")
        print(pre, "beta done", flush=True)
    elif mode == "fullval":
        tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl")
        fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
        for seed in range(1, 11):
            s = strat_sub(tr, NTR, 1000 + seed)
            for name in ("DDE-ACO", "GA"):
                if (name, seed, 0, 0.04) in done: continue
                r = run_one(name, ALG[name], s, va, fs, seed)
                open(out, "a").write(json.dumps(r) + "\n")
        print(pre, "fullval done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
