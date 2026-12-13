"""Evaluation for revision round 4: kNN wrapper (main split) and N-BaIoT (device-disjoint).
For every wrapper run: the final model is trained on the full training split with the selected
features and scored on the test split (macro-F1 over the test labels).
Rankings (MI, mRMR, RFE(DT), DT-importance) are fitted on the same 4,000-record training subsample;
'matched k' uses DDE-ACO's k for that seed, 'own k' chooses k on the 2,000-record validation subsample
with the same classifier (grid 1..30, then every 5th).
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import f1_score
sys.path.insert(0, os.environ["CS_WORKDIR"])
import fsopt
from run_exp import strat_sub, NTR, NVA
from sel_ownk import mrmr_order

warnings.filterwarnings("ignore")
C = os.environ["CS_WORKDIR"] + "/.cache"


def model(kind, seed):
    return DecisionTreeClassifier(random_state=seed, **fsopt.TREE) if kind == "dt" else KNeighborsClassifier(n_neighbors=5)


def score(kind, cols, tr, te, seed):
    Xtr, Xte = tr[cols].values.astype(float), te[cols].values.astype(float)
    if kind == "knn":
        sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = model(kind, seed).fit(Xtr, tr.y.values)
    return f1_score(te.y, m.predict(Xte), average="macro", labels=sorted(te.y.unique()))


def orders(X, y, seed):
    o = {"MI": np.argsort(-mutual_info_classif(X, y, random_state=seed)),
         "DT-importance": np.argsort(-DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(X, y).feature_importances_),
         "mRMR": mrmr_order(X, y, seed)}
    step = 1 if X.shape[1] <= 40 else 5
    o["RFE"] = np.argsort(RFE(DecisionTreeClassifier(random_state=seed, **fsopt.TREE), n_features_to_select=1,
                              step=step).fit(X, y).ranking_, kind="stable")
    return o


def grid(D):
    return sorted(set(list(range(1, min(D, 30) + 1)) + list(range(30, D + 1, 5)) + [D]))


def eval_runs(R, tr, va, te, kind, key):
    """R: runs of one fold/setting. Returns rows of test F1 for wrappers, rankings and all features."""
    fs = [x for x in tr.columns if x not in ("y", "sub", "file", "dev")]
    rows = []
    for seed in sorted(R.seed.unique()):
        Rs = R[R.seed == seed]
        for _, r in Rs.iterrows():
            cols = [f for f, m in zip(fs, r["mask"]) if m]
            rows.append(dict(**key, seed=seed, algo=r.algo, k=len(cols), f1=score(kind, cols, tr, te, seed)))
        s = strat_sub(tr, NTR, 1000 + seed); v = strat_sub(va, NVA, 2000 + seed)
        k = int(Rs[Rs.algo == "DDE-ACO"].k.iloc[0])
        for name, o in orders(s[fs].values, s.y.values, seed).items():
            rows.append(dict(**key, seed=seed, algo=name + " (matched k)", k=k,
                             f1=score(kind, [fs[i] for i in o[:k]], tr, te, seed)))
            vs = {kk: score(kind, [fs[i] for i in o[:kk]], s, v, seed) for kk in grid(len(fs))}
            kb = max(vs, key=lambda kk: (round(vs[kk], 4), -kk))
            rows.append(dict(**key, seed=seed, algo=name + " (own k)", k=kb,
                             f1=score(kind, [fs[i] for i in o[:kb]], tr, te, seed)))
        rows.append(dict(**key, seed=seed, algo="All features", k=len(fs), f1=score(kind, fs, tr, te, seed)))
    return rows


def knn(pre):
    R = pd.DataFrame([json.loads(l) for l in open(C + f"/rev2_knn_{pre}.jsonl")]).drop_duplicates(["algo", "seed"])
    tr, va, te = [pd.read_pickle(C + f"/{pre}_{n}.pkl") for n in ("tr", "va", "te")]
    pd.DataFrame(eval_runs(R, tr, va, te, "knn", dict(setting=pre))).to_pickle(C + f"/eval_knn_{pre}.pkl")


def nbaiot(mode="dd", kind="dt"):
    import glob
    R = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in glob.glob(C + f"/nb_{mode}_w*.jsonl")])
    R = R.drop_duplicates(["algo", "seed", "dev"])
    from run_nb import fold
    rows = []
    for dev in sorted(R.dev.unique()):
        tr, va, te = fold(dev)
        rows += eval_runs(R[R.dev == dev], tr, va, te, kind, dict(dev=dev))
        print(mode, dev, flush=True)
    pd.DataFrame(rows).to_pickle(C + f"/eval_nb_{mode}.pkl")


if __name__ == "__main__":
    if sys.argv[1] == "knn":
        knn(sys.argv[2])
    else:
        nbaiot(sys.argv[2], sys.argv[3])
