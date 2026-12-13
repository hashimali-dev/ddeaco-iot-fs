"""N-BaIoT experiments (high-dimensional setting, D = 115 before constant removal).
Usage: python run_nb.py <mode> [worker] [nworkers]
  dd     -> device-disjoint: each of the 9 devices held out in turn (test), the other 8 split 75/25
            into train/validation; seeds 1..3; DDE-ACO, GA, random search (600 evaluations)
  budget -> device-disjoint, seed 1, DDE-ACO with 2,400 evaluations
  knn    -> device-disjoint, seed 1, DDE-ACO, GA, random search with the 5-NN wrapper
Test labels are those of the held-out device that also occur in training.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, BUDGET, NTR, NVA
from run_rev import run_random
from run_rev2 import KNNProblem

C = os.environ["CS_WORKDIR"] + "/.cache"
ALG = {"DDE-ACO": fsopt.run_hybrid, "GA": fsopt.run_ga, "Random search": run_random}


def fold(dev):
    path = C + f"/nb_dd_{dev}_tr.pkl"
    if not os.path.exists(path):
        A = pd.read_pickle(C + "/nb_all.pkl")
        rest, te = A[A.dev != dev], A[A.dev == dev]
        te = te[te.y.isin(set(rest.y))]
        tr, va = train_test_split(rest, test_size=0.25, stratify=rest.y, random_state=7)
        for n, x in [("tr", tr), ("va", va), ("te", te)]:
            x.drop(columns="dev").to_pickle(C + f"/nb_dd_{dev}_{n}.pkl")
    return [pd.read_pickle(C + f"/nb_dd_{dev}_{n}.pkl") for n in ("tr", "va", "te")]


def main(mode, w=0, nw=1):
    devs = sorted(pd.read_pickle(C + "/nb_all.pkl").dev.unique())
    out = C + f"/nb_{mode}_w{w}.jsonl"
    done = set()
    for f in [C + f"/nb_{mode}_w{i}.jsonl" for i in range(nw)]:
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l); done.add((r["algo"], r["seed"], r["dev"]))
    seeds = (1, 2, 3) if mode == "dd" else (1,)
    jobs = [(d, s) for d in devs for s in seeds]
    for i, (dev, seed) in enumerate(jobs):
        if i % nw != w: continue
        tr, va, te = fold(dev)
        fs = [x for x in tr.columns if x != "y"]
        s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
        mi = mutual_info_classif(s[fs].values, s.y.values, random_state=seed)
        algs = {"DDE-ACO": ALG["DDE-ACO"]} if mode == "budget" else ALG
        for name, fn in algs.items():
            if (name, seed, dev) in done: continue
            budget = 2400 if mode == "budget" else BUDGET
            if mode == "knn":
                P = KNNProblem(s[fs].values.astype(float), s.y.values, v[fs].values.astype(float), v.y.values, mi,
                               alpha=0.96, beta=0.04, gamma=0.0, budget=budget, seed=seed)
            else:
                P = fsopt.Problem(s[fs].values, s.y.values, v[fs].values, v.y.values, mi,
                                  alpha=0.95, beta=0.04, gamma=0.01, budget=budget, seed=seed)
            t = time.time(); fn(P, np.random.default_rng(seed))
            r = dict(algo=name, seed=seed, dev=dev, fit=float(P.best[0]), mask=[int(b) for b in P.best[1]],
                     k=int(P.best[1].sum()), evals=P.n_eval, wall=time.time() - t)
            open(out, "a").write(json.dumps(r) + "\n")
        print(mode, dev, seed, flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 1)
