"""Prepare N-BaIoT (UCI 442, official archive) for the leakage-controlled protocol.
Per device and traffic file: exact duplicates removed, then at most CAP records sampled (seeded).
Across the pooled sample: exact duplicates and label-conflicting feature vectors removed,
constant features dropped. Labels: benign + 5 Gafgyt + 5 Mirai attack types (11 classes).
Writes nb_all.pkl (with a `dev` column) and nb_log.json.
"""
import os, glob, json, hashlib
import numpy as np, pandas as pd

C = os.environ["CS_WORKDIR"] + "/.cache"
RAW = C + "/nbaiot/raw"
CAP = 3000


def main():
    parts, log = [], {"files": {}}
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(RAW + "/*/*.csv") + glob.glob(RAW + "/*/*/*.csv")):
        rel = os.path.relpath(f, RAW)
        dev = rel.split("/")[0]
        if rel.startswith("demonstrate"):
            continue
        lab = "benign" if rel.endswith("benign_traffic.csv") else \
            rel.split("/")[1].split("_")[0] + "_" + os.path.basename(f)[:-4]
        d = pd.read_csv(f, dtype=np.float32)
        n0 = len(d); d = d.drop_duplicates()
        if len(d) > CAP:
            d = d.sample(CAP, random_state=int(rng.integers(1e9)))
        d["y"] = lab; d["dev"] = dev
        log["files"][rel] = dict(rows=n0, unique=int(min(n0, len(d)) if len(d) < CAP else -1), kept=len(d))
        parts.append(d)
    A = pd.concat(parts, ignore_index=True)
    fs = [c for c in A.columns if c not in ("y", "dev")]
    log["pooled"] = len(A)
    dup = A.duplicated(fs + ["y"], keep="first"); A = A[~dup]
    log["exact_dup_removed"] = int(dup.sum())
    g = A.groupby(fs, sort=False).y.transform("nunique"); conf = g > 1
    A = A[~conf]; log["conflicting_removed"] = int(conf.sum())
    const = [c for c in fs if A[c].nunique() <= 1]
    A = A.drop(columns=const); log["constant_dropped"] = const
    log["n"] = len(A); log["D"] = A.shape[1] - 2
    log["classes"] = A.y.value_counts().to_dict()
    log["devices"] = A.groupby("dev").y.unique().apply(sorted).to_dict()
    A.reset_index(drop=True).to_pickle(C + "/nb_all.pkl")
    json.dump(log, open(C + "/nb_log.json", "w"), indent=1, default=str)
    print(log["n"], log["D"], log["exact_dup_removed"], log["conflicting_removed"], len(const))


if __name__ == "__main__":
    main()
