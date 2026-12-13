"""Statistics on evaluated runs: summary tables, Wilcoxon+Holm, A12, stability."""
import itertools, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

C = os.environ["CS_WORKDIR"] + "/.cache"
REF = "DDE-ACO"


def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum(); eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def jaccard_stability(masks):
    M = np.array(masks, bool); s = []
    for i, j in itertools.combinations(range(len(M)), 2):
        u = (M[i] | M[j]).sum(); s.append((M[i] & M[j]).sum() / u if u else 1.0)
    return float(np.mean(s))


def summarise(pre):
    ev = pd.read_pickle(C + f"/eval_{pre}.pkl")
    cols = ["f1", "acc", "mcc", "far", "k", "nodes", "depth", "bytes", "lat_ns", "f1_rf"] + (["f1_fd"] if "f1_fd" in ev else [])
    g = ev.groupby("algo")
    summ = g[cols].agg(["mean", "std"])
    stab = g["mask"].apply(lambda m: jaccard_stability(list(m)) if len(m) > 1 else np.nan)
    wall = g["wall"].mean() if "wall" in ev else None
    ref = ev[ev.algo == REF].set_index("seed")
    rows = []
    for a in ev.algo.unique():
        if a in (REF, "All features"):
            continue
        o = ev[ev.algo == a].set_index("seed")
        s = ref.index.intersection(o.index)
        x, y = ref.loc[s, "f1"].values, o.loc[s, "f1"].values
        p = wilcoxon(x, y, zero_method="zsplit").pvalue if np.any(x != y) else 1.0
        rows.append(dict(algo=a, n=len(s), d_mean=float((x - y).mean()), p=p, A12=a12(x, y),
                         wins=int((x > y).sum()), ties=int((x == y).sum()), losses=int((x < y).sum())))
    tst = pd.DataFrame(rows); tst["p_holm"] = holm(tst.p.values)
    return ev, summ, stab, wall, tst
