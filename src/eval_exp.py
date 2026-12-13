"""Evaluate selected subsets on the untouched test split + matched-k filter/embedded baselines."""
import os, sys, json, subprocess, tempfile
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_classif, chi2, f_classif, RFE
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, recall_score
sys.path.insert(0, os.environ["CS_WORKDIR"])
from run_exp import strat_sub, NTR
import fsopt

C = os.environ["CS_WORKDIR"] + "/.cache"
BENIGN = {"cic": "Benign", "edge": "Normal", "edges": "Normal", "ton": "normal", "cicfd": "Benign"}

CSRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc,char**argv){
 FILE*f=fopen(argv[1],"rb"); int n,nf,ns; fread(&n,4,1,f); fread(&nf,4,1,f); fread(&ns,4,1,f);
 short*feat=malloc(2*n); float*thr=malloc(4*n); int*l=malloc(4*n); int*r=malloc(4*n); short*cls=malloc(2*n);
 fread(feat,2,n,f); fread(thr,4,n,f); fread(l,4,n,f); fread(r,4,n,f); fread(cls,2,n,f);
 float*X=malloc(4*(size_t)ns*nf); fread(X,4,(size_t)ns*nf,f); fclose(f);
 volatile long acc=0; struct timespec a,b; int reps=20;
 clock_gettime(CLOCK_MONOTONIC,&a);
 for(int k=0;k<reps;k++) for(int i=0;i<ns;i++){ const float*x=X+(size_t)i*nf; int nd=0;
   while(l[nd]>=0){ nd = (x[feat[nd]]<=thr[nd])? l[nd]: r[nd]; } acc+=cls[nd]; }
 clock_gettime(CLOCK_MONOTONIC,&b);
 double ns_per=((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/((double)ns*reps);
 printf("%.2f\n",ns_per); return 0; }
"""
_BIN = None


def _cbin():
    global _BIN
    if _BIN is None:
        d = tempfile.mkdtemp(); src = d + "/t.c"; _BIN = d + "/t"
        open(src, "w").write(CSRC)
        subprocess.check_call(["gcc", "-O2", "-o", _BIN, src])
    return _BIN


def c_latency_ns(clf, Xte):
    t = clf.tree_; n = t.node_count
    path = tempfile.mktemp()
    with open(path, "wb") as f:
        np.array([n, Xte.shape[1], len(Xte)], np.int32).tofile(f)
        np.maximum(t.feature, 0).astype(np.int16).tofile(f)
        t.threshold.astype(np.float32).tofile(f)
        t.children_left.astype(np.int32).tofile(f)
        t.children_right.astype(np.int32).tofile(f)
        t.value[:, 0, :].argmax(1).astype(np.int16).tofile(f)
        Xte.astype(np.float32).tofile(f)
    out = subprocess.check_output([_cbin(), path]).decode().strip()
    os.remove(path)
    return float(out)


def evaluate(mask, tr, te, fs, benign, seed=0, latency=False, rf=False, fd=None):
    cols = [f for f, m in zip(fs, mask) if m]
    clf = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(tr[cols].values, tr.y.values)
    p = clf.predict(te[cols].values)
    isb = te.y.values == benign
    labs = sorted(np.unique(te.y.values))
    r = dict(k=len(cols), f1=f1_score(te.y, p, average="macro", labels=labs), acc=accuracy_score(te.y, p),
             mcc=matthews_corrcoef(te.y, p), far=float(np.mean(p[isb] != benign)),
             nodes=int(clf.tree_.node_count), depth=int(clf.get_depth()),
             bytes=int(clf.tree_.node_count * 14))  # int16 feat + f32 thr + 2x int32 child (leaf class packed)
    if latency:
        r["lat_ns"] = c_latency_ns(clf, te[cols].values[:5000])
    if rf:
        m2 = RandomForestClassifier(n_estimators=50, max_depth=16, random_state=seed, n_jobs=1).fit(tr[cols].values, tr.y.values)
        r["f1_rf"] = f1_score(te.y, m2.predict(te[cols].values), average="macro", labels=labs)
    if fd is not None:
        ftr, fte = fd
        m3 = DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(ftr[cols].values, ftr.y.values)
        r["f1_fd"] = f1_score(fte.y, m3.predict(fte[cols].values), average="macro",
                              labels=sorted(fte.y.unique()))
    return r, clf, p


def topk(scores, k):
    m = np.zeros(len(scores), bool); m[np.argsort(-np.nan_to_num(scores, nan=-1))[:k]] = True; return m


def mrmr(X, y, k, seed):
    rel = mutual_info_classif(X, y, random_state=seed)
    # redundancy via absolute Pearson correlation (fast mRMR variant, Peng et al. 2005 style MID with |r| proxy)
    R = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
    sel = [int(np.argmax(rel))]
    while len(sel) < k:
        cand = [j for j in range(X.shape[1]) if j not in sel]
        sc = [rel[j] - R[j, sel].mean() * rel.max() for j in cand]
        sel.append(cand[int(np.argmax(sc))])
    m = np.zeros(X.shape[1], bool); m[sel] = True; return m


def baselines(s, fs, k, seed):
    X, y = s[fs].values, s.y.values
    out = {}
    out["MI top-k"] = topk(mutual_info_classif(X, y, random_state=seed), k)
    out["Chi2 top-k"] = topk(chi2(MinMaxScaler().fit_transform(X), y)[0], k)
    out["ANOVA-F top-k"] = topk(f_classif(X, y)[0], k)
    out["DT-importance top-k"] = topk(DecisionTreeClassifier(random_state=seed, **fsopt.TREE).fit(X, y).feature_importances_, k)
    out["RF-importance top-k"] = topk(RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1).fit(X, y).feature_importances_, k)
    out["RFE (DT)"] = RFE(DecisionTreeClassifier(random_state=seed, **fsopt.TREE), n_features_to_select=k).fit(X, y).support_
    lr = LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=300).fit(StandardScaler().fit_transform(X), y)
    out["L1-LR top-k"] = topk(np.abs(lr.coef_).sum(0), k)
    out["mRMR"] = mrmr(X, y, k, seed)
    rr = np.random.default_rng(seed); m = np.zeros(len(fs), bool); m[rr.choice(len(fs), k, replace=False)] = True
    out["Random-k"] = m
    return out


def main(pre, part="all"):
    import warnings; warnings.filterwarnings("ignore")
    tr = pd.read_pickle(C + f"/{pre}_tr.pkl"); te = pd.read_pickle(C + f"/{pre}_te.pkl")
    fs = [x for x in tr.columns if x not in ("y", "sub", "file")]
    fd = (pd.read_pickle(C + "/cic_fdtr.pkl"), pd.read_pickle(C + "/cic_fdte.pkl")) if pre == "cic" else None
    runs = pd.DataFrame([json.loads(l) for l in open(C + f"/runs_{pre}.jsonl")]).drop_duplicates(["algo", "seed"])
    rows = []
    for _, r in (runs.iterrows() if part in ("all", "A") else iter(())):
        ev, _, _ = evaluate(np.array(r["mask"], bool), tr, te, fs, BENIGN[pre], seed=r.seed,
                            latency=True, rf=True, fd=fd)
        rows.append(dict(algo=r.algo, seed=r.seed, fit=r.fit, wall=r.wall, family="wrapper", mask=r["mask"], **ev))
    hyb = runs[runs.algo == "DDE-ACO"].set_index("seed")
    for seed in (sorted(hyb.index) if part in ("all", "B") else []):
        s = strat_sub(tr, NTR, 1000 + seed)
        k = int(hyb.loc[seed, "k"])
        for name, m in baselines(s, fs, k, seed).items():
            ev, _, _ = evaluate(m, tr, te, fs, BENIGN[pre], seed=seed, latency=True, rf=True, fd=fd)
            rows.append(dict(algo=name, seed=seed, family="filter/embedded (k matched)", mask=[int(b) for b in m], **ev))
    if part in ("all", "B"):
        ev, clf, p = evaluate(np.ones(len(fs), bool), tr, te, fs, BENIGN[pre], seed=0, latency=True, rf=True, fd=fd)
        rows.append(dict(algo="All features", seed=0, family="reference", mask=[1] * len(fs), **ev))
    suffix = "" if part == "all" else "_" + part
    pd.DataFrame(rows).to_pickle(C + f"/eval_{pre}{suffix}.pkl")
    print(pre, "evaluated", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "all")
