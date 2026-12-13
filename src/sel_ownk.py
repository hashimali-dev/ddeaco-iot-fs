"""Ranking selectors that choose their own k on validation data, with selection time measured.
For each seed: rank features on the same fitness subsample the wrappers saw, pick the k (1..D) with the
highest validation macro-F1 of the same decision tree, retrain on the full training split, test once."""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, f_classif, RFE
from sklearn.metrics import f1_score
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, NTR, NVA
from eval_exp import evaluate, mrmr, BENIGN

C = os.environ["CS_WORKDIR"] + "/.cache"
warnings.filterwarnings("ignore")


def rankings(X, y, seed):
    """Return {name: (order of feature indices, best first), seconds}."""
    out = {}
    t = time.time(); s = mutual_info_classif(X, y, random_state=seed); out["MI"] = (np.argsort(-s), time.time() - t)
    t = time.time(); s = np.nan_to_num(f_classif(X, y)[0], nan=-1); out["ANOVA-F"] = (np.argsort(-s), time.time() - t)
    t = time.time(); s = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(X, y).feature_importances_
    out["DT-importance"] = (np.argsort(-s), time.time() - t)
    t = time.time(); s = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1).fit(X, y).feature_importances_
    out["RF-importance"] = (np.argsort(-s), time.time() - t)
    t = time.time(); r = RFE(DecisionTreeClassifier(random_state=seed, **fsopt.TREE), n_features_to_select=1).fit(X, y).ranking_
    out["RFE (DT)"] = (np.argsort(r), time.time() - t)
    return out


def mrmr_order(X, y, seed):
    rel = mutual_info_classif(X, y, random_state=seed)
    R = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
    sel = [int(np.argmax(rel))]
    while len(sel) < X.shape[1]:
        cand = [j for j in range(X.shape[1]) if j not in sel]
        sc = [rel[j] - R[j, sel].mean() * rel.max() for j in cand]
        sel.append(cand[int(np.argmax(sc))])
    return np.array(sel)


def main(pre, seeds=range(1, 31)):
    tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); va = pd.read_pickle(C + f"/{pre}_va.pkl"); te = pd.read_pickle(C + f"/{pre}_te.pkl")
    fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
    rows = []
    for seed in seeds:
        s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
        X, y, Xv, yv = s[fs].values, s.y.values, v[fs].values, v.y.values
        R = rankings(X, y, seed)
        t = time.time(); R["mRMR"] = (mrmr_order(X, y, seed), time.time() - t)
        for name, (order, secs) in R.items():
            t = time.time(); best = (-1, 1)
            for k in range(1, len(fs) + 1):
                cols = order[:k]
                p = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(X[:, cols], y).predict(Xv[:, cols])
                f = f1_score(yv, p, average="macro")
                if f > best[0] + 1e-12:
                    best = (f, k)
            ksecs = time.time() - t
            mask = np.zeros(len(fs), bool); mask[order[:best[1]]] = True
            ev, _, _ = evaluate(mask, tr, te, fs, BENIGN[pre], seed=seed)
            rows.append(dict(algo=name + " (own k)", seed=seed, val_f1=best[0], rank_s=secs, ksearch_s=ksecs,
                             sel_s=secs + ksecs, mask=[int(b) for b in mask], **ev))
        print(pre, "seed", seed, flush=True)
    pd.DataFrame(rows).to_pickle(C + f"/ownk_{pre}.pkl")


if __name__ == "__main__":
    main(sys.argv[1])
