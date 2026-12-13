"""Evaluation of the revision experiments.
splits : test F1 per (split, seed) for wrappers, matched-k rankings and all features
beta   : objective-matched comparison of DDE-ACO with rankings at each beta (same fitness, same samples)
fullval: test F1 and optimism of full-validation fitness vs the original 2,000-record fitness
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import f1_score
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, NTR, NVA
from sel_ownk import mrmr_order
from run_rev import outer_split

warnings.filterwarnings("ignore")
C = os.environ["CS_WORKDIR"] + "/.cache"
RANKERS = ("RFE", "DT-importance", "MI", "mRMR", "RF-importance")


def orders(X, y, seed):
    o = {}
    o["MI"] = np.argsort(-mutual_info_classif(X, y, random_state=seed))
    o["DT-importance"] = np.argsort(-DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(X, y).feature_importances_)
    o["RF-importance"] = np.argsort(-RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1).fit(X, y).feature_importances_)
    o["RFE"] = np.argsort(RFE(DecisionTreeClassifier(random_state=seed, **fsopt.TREE), n_features_to_select=1).fit(X, y).ranking_)
    o["mRMR"] = mrmr_order(X, y, seed)
    return o


def f1_test(cols, tr, te, seed):
    labs = sorted(np.unique(te.y.values))
    clf = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(tr[cols].values, tr.y.values)
    return f1_score(te.y, clf.predict(te[cols].values), average="macro", labels=labs), int(clf.tree_.node_count)


def splits(pre):
    R = pd.DataFrame([json.loads(l) for l in open(C + f"/rev_splits_{pre}.jsonl")]).drop_duplicates(["algo", "seed", "split"])
    rows = []
    for j in sorted(R.split.unique()):
        tr, va, te = outer_split(pre, j)
        fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
        for seed in sorted(R[R.split == j].seed.unique()):
            s = strat_sub(tr, NTR, 1000 + seed)
            Rj = R[(R.split == j) & (R.seed == seed)]
            for _, r in Rj.iterrows():
                cols = [f for f, m in zip(fs, r["mask"]) if m]
                f1, nodes = f1_test(cols, tr, te, seed)
                rows.append(dict(split=j, seed=seed, algo=r.algo, k=len(cols), f1=f1, nodes=nodes))
            k = int(Rj[Rj.algo == "DDE-ACO"].k.iloc[0])
            for name, o in orders(s[fs].values, s.y.values, seed).items():
                cols = [fs[i] for i in o[:k]]
                f1, nodes = f1_test(cols, tr, te, seed)
                rows.append(dict(split=j, seed=seed, algo=name + " (matched k)", k=k, f1=f1, nodes=nodes))
            f1, nodes = f1_test(fs, tr, te, seed)
            rows.append(dict(split=j, seed=seed, algo="All features", k=len(fs), f1=f1, nodes=nodes))
        print(pre, "split", j, flush=True)
    pd.DataFrame(rows).to_pickle(C + f"/reveval_splits_{pre}.pkl")


def fit_parts(cols_idx, Xs, ys, Xv, yv, seed):
    clf = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(Xs[:, cols_idx], ys)
    return f1_score(yv, clf.predict(Xv[:, cols_idx]), average="macro"), clf.tree_.node_count


def fit_value(parts, k, D, beta, gamma=0.01):
    f1, nodes = parts; nmax = 2 ** (fsopt.TREE["max_depth"] + 1) - 1
    return (1 - beta - gamma) * (1 - f1) + beta * k / D + gamma * min(1, nodes / nmax)


def fitness_of(cols_idx, Xs, ys, Xv, yv, D, seed, beta):
    return fit_value(fit_parts(cols_idx, Xs, ys, Xv, yv, seed), len(cols_idx), D, beta)


def beta(pre):
    tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl"); te = pd.read_pickle(C + f"/{pre}_te.pkl")
    fs = [x for x in tr.columns if x not in ("y", "sub", "file")]; D = len(fs)
    B = pd.DataFrame([json.loads(l) for l in open(C + f"/rev_beta_{pre}.jsonl")]).drop_duplicates(["seed", "beta"])
    M = pd.DataFrame([json.loads(l) for l in open(C + f"/runs_{pre}.jsonl")]).drop_duplicates(["algo", "seed"])
    M = M[(M.algo == "DDE-ACO") & (M.seed <= 10)].assign(beta=0.04)
    B = pd.concat([B, M[B.columns.intersection(M.columns)]], ignore_index=True)
    rows, curve = [], []
    for seed in range(1, 11):
        s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
        Xs, ys, Xv, yv = s[fs].values, s.y.values, v[fs].values, v.y.values
        O = orders(Xs, ys, seed)
        for name, o in O.items():          # test-F1 curve of each ranking (k = 1..D)
            for k in range(1, D + 1):
                f1, nodes = f1_test([fs[i] for i in o[:k]], tr, te, seed)
                parts = fit_parts(o[:k], Xs, ys, Xv, yv, seed)
                curve.append(dict(seed=seed, ranker=name, k=k, f1=f1, nodes=nodes,
                                  fits={b: fit_value(parts, k, D, b) for b in (0.0, 0.01, 0.04, 0.1, 0.2)}))
        for b in (0.0, 0.01, 0.04, 0.1, 0.2):
            r = B[(B.seed == seed) & (B.beta == b)].iloc[0]
            idx = np.flatnonzero(r["mask"]); cols = [fs[i] for i in idx]
            f1, nodes = f1_test(cols, tr, te, seed)
            rows.append(dict(seed=seed, beta=b, method="DDE-ACO", k=len(cols), f1=f1, nodes=nodes,
                             fit=fitness_of(idx, Xs, ys, Xv, yv, D, seed, b)))
            for name in O:
                cs = [c for c in curve if c["seed"] == seed and c["ranker"] == name]
                best = min(cs, key=lambda c: c["fits"][b])
                rows.append(dict(seed=seed, beta=b, method=name + " (same fitness)", k=best["k"], f1=best["f1"],
                                 nodes=best["nodes"], fit=best["fits"][b]))
        print(pre, "beta seed", seed, flush=True)
    pd.DataFrame(rows).to_pickle(C + f"/reveval_beta_{pre}.pkl")
    pd.DataFrame([{k: v for k, v in c.items() if k != "fits"} for c in curve]).to_pickle(C + f"/reveval_curve_{pre}.pkl")


def fullval(pre):
    tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl"); te = pd.read_pickle(C + f"/{pre}_te.pkl")
    fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
    FV = pd.DataFrame([json.loads(l) for l in open(C + f"/rev_fullval_{pre}.jsonl")]).drop_duplicates(["algo", "seed"]).assign(fitness="full validation")
    OR = pd.DataFrame([json.loads(l) for l in open(C + f"/runs_{pre}.jsonl")]).drop_duplicates(["algo", "seed"])
    OR = OR[OR.algo.isin(["DDE-ACO", "GA"]) & (OR.seed <= 10)].assign(fitness="2,000-record subsample")
    rows = []
    for _, r in pd.concat([FV, OR], ignore_index=True).iterrows():
        seed = int(r.seed); s = strat_sub(tr, NTR, 1000 + seed)
        vfit = va if r.fitness == "full validation" else strat_sub(va, NVA, 2000 + seed)
        cols = [f for f, m in zip(fs, r["mask"]) if m]
        clf = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(s[cols].values, s.y.values)
        labs = sorted(np.unique(te.y.values))
        f_fit = f1_score(vfit.y, clf.predict(vfit[cols].values), average="macro")
        f_te_same = f1_score(te.y, clf.predict(te[cols].values), average="macro", labels=labs)
        f1, nodes = f1_test(cols, tr, te, seed)
        rows.append(dict(algo=r.algo, fitness=r.fitness, seed=seed, k=len(cols), f1=f1, nodes=nodes,
                         f1_fit_sample=f_fit, f1_test_same_tree=f_te_same, optimism=f_fit - f_te_same, wall=r.wall))
        if r.algo == "DDE-ACO" and r.fitness == "full validation":
            O = orders(s[fs].values, s.y.values, seed)
            for name in ("MI", "RFE"):
                c2 = [fs[i] for i in O[name][:len(cols)]]
                f1b, nb = f1_test(c2, tr, te, seed)
                rows.append(dict(algo=name + " (matched k)", fitness="full validation", seed=seed, k=len(c2), f1=f1b, nodes=nb))
    pd.DataFrame(rows).to_pickle(C + f"/reveval_fullval_{pre}.pkl")
    print(pre, "fullval evaluated", flush=True)


if __name__ == "__main__":
    {"splits": splits, "beta": beta, "fullval": fullval}[sys.argv[1]](sys.argv[2])
