"""Revision round 4 experiments.
Usage: python run_rev2.py <mode> <pre>
  rs  -> outer splits 1..10, seeds 1..3: low-density random search (p ~ U[0.02, 0.3]) and
         size-matched random search (exactly DDE-ACO's k for that split and seed), 600 evaluations each
  knn -> main split, seeds 1..10: DDE-ACO, GA and random search with a kNN (k=5) wrapper classifier
         (features standardised on the training subsample; no tree-node term: gamma = 0)
"""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, BUDGET, NTR, NVA
from run_rev import outer_split, run_random

C = os.environ["CS_WORKDIR"] + "/.cache"


def run_lowdens(P, rng):
    while not P.done():
        P.f(rng.random(P.D) < rng.uniform(0.02, 0.3))
    return P.best


def make_sizematched(k):
    def run(P, rng):
        tries = 0
        while not P.done() and tries < 50 * BUDGET:   # stop if the k-subsets run out
            m = np.zeros(P.D, bool); m[rng.choice(P.D, k, replace=False)] = True
            P.f(m); tries += 1
        return P.best
    return run


class KNNProblem(fsopt.Problem):
    """Same fitness and budget as Problem, with a 5-NN classifier and no complexity term."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        sc = StandardScaler().fit(self.Xtr)
        self.Xtr = sc.transform(self.Xtr); self.Xva = sc.transform(self.Xva)

    def f(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            mask = mask.copy(); mask[int(np.argmax(self.mi))] = True
        key = mask.tobytes()
        if key in self.cache:
            return self.cache[key], mask
        if self.n_eval >= self.budget:
            return np.inf, mask
        clf = KNeighborsClassifier(n_neighbors=5, n_jobs=1).fit(self.Xtr[:, mask], self.ytr)
        f1 = f1_score(self.yva, clf.predict(self.Xva[:, mask]), average="macro")
        fit = self.a * (1 - f1) + self.b * mask.sum() / self.D
        self.cache[key] = fit; self.n_eval += 1
        if fit < self.best[0]:
            self.best = (fit, mask.copy())
        self.trace.append(self.best[0])
        return fit, mask


def rec(name, P, wall, seed):
    return dict(algo=name, seed=seed, fit=float(P.best[0]), mask=[int(b) for b in P.best[1]],
                k=int(P.best[1].sum()), evals=P.n_eval, wall=wall)


def main(mode, pre):
    out = C + f"/rev2_{mode}_{pre}.jsonl"
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["algo"], r["seed"], r.get("split", 0)))
    if mode == "rs":
        R = pd.DataFrame([json.loads(l) for l in open(C + f"/rev_splits_{pre}.jsonl")]).drop_duplicates(["algo", "seed", "split"])
        for j in range(1, 11):
            tr, va, te = outer_split(pre, j)
            fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
            for seed in range(1, 4):
                s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
                k = int(R[(R.algo == "DDE-ACO") & (R.split == j) & (R.seed == seed)].k.iloc[0])
                mi = mutual_info_classif(s[fs].values, s.y.values, random_state=seed)
                for name, fn in [("Random search (low density)", run_lowdens),
                                 ("Random search (size-matched)", make_sizematched(k))]:
                    if (name, seed, j) in done: continue
                    P = fsopt.Problem(s[fs].values, s.y.values, v[fs].values, v.y.values, mi,
                                      alpha=0.95, beta=0.04, gamma=0.01, budget=BUDGET, seed=seed)
                    t = time.time(); fn(P, np.random.default_rng(seed)); r = rec(name, P, time.time() - t, seed)
                    r["split"] = j; open(out, "a").write(json.dumps(r) + "\n")
            print(pre, "split", j, flush=True)
    elif mode == "knn":
        tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl")
        fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
        for seed in range(1, 11):
            s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
            mi = mutual_info_classif(s[fs].values, s.y.values, random_state=seed)
            for name, fn in [("DDE-ACO", fsopt.run_hybrid), ("GA", fsopt.run_ga), ("Random search", run_random)]:
                if (name, seed, 0) in done: continue
                P = KNNProblem(s[fs].values.astype(float), s.y.values, v[fs].values.astype(float), v.y.values, mi,
                               alpha=0.96, beta=0.04, gamma=0.0, budget=BUDGET, seed=seed)
                t = time.time(); fn(P, np.random.default_rng(seed))
                open(out, "a").write(json.dumps(rec(name, P, time.time() - t, seed)) + "\n")
            print(pre, "knn seed", seed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
