"""Leakage-controlled preprocessing for Edge-IIoTset (strict) and TON_IoT network data."""
import os, json
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split

C = os.environ["CS_WORKDIR"] + "/.cache"

EDGE_ID = ['frame.time', 'ip.src_host', 'ip.dst_host', 'arp.dst.proto_ipv4', 'arp.src.proto_ipv4',
           'icmp.transmit_timestamp', 'tcp.srcport', 'tcp.dstport', 'udp.port', 'http.file_data',
           'http.request.full_uri', 'http.request.uri.query', 'tcp.payload', 'tcp.options', 'mqtt.msg',
           'tcp.checksum', 'icmp.checksum', 'tcp.ack_raw', 'udp.stream', 'Attack_label']
EDGE_STRICT_EXTRA = ['tcp.seq', 'tcp.ack', 'dns.qry.name']
TON_ID = ['src_ip', 'dst_ip', 'src_port', 'dst_port', 'dns_query', 'ssl_subject', 'ssl_issuer',
          'http_uri', 'http_user_agent', 'label']


def clean_split(X, y, pre, log, min_class=50):
    for c in X.columns:
        if not is_numeric_dtype(X[c]):
            num = pd.to_numeric(X[c], errors="coerce")
            X[c] = num if num.notna().mean() > 0.99 else X[c].astype(object).astype(str)
    strcols = [c for c in X.columns if not is_numeric_dtype(X[c])]
    log["categorical"] = strcols
    df = pd.concat([X, y.rename("y")], axis=1)
    n0 = len(df); df = df.drop_duplicates(); log["exact_duplicates_removed"] = n0 - len(df)
    fc = [c for c in df.columns if c != "y"]
    g = df.groupby(fc, dropna=False)["y"].transform("nunique")
    log["conflicting_rows_removed"] = int((g > 1).sum()); df = df[g == 1]
    vc = df.y.value_counts(); small = vc[vc < min_class].index.tolist()
    log["classes_dropped_lt50"] = {k: int(vc[k]) for k in small}; df = df[~df.y.isin(small)]
    const = [c for c in fc if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=const); log["constant_dropped"] = const
    log["final"] = list(df.shape); log["class_counts"] = df.y.value_counts().to_dict()
    tr, te = train_test_split(df, test_size=0.2, stratify=df.y, random_state=0)
    tr, va = train_test_split(tr, test_size=0.25, stratify=tr.y, random_state=0)
    tr, va, te = tr.copy(), va.copy(), te.copy()
    for c in [c for c in strcols if c in df.columns]:
        cats = {v: i for i, v in enumerate(sorted(tr[c].unique()))}
        for d in (tr, va, te):
            d[c] = d[c].map(cats).fillna(-1).astype(float)
    for d in (tr, va, te):
        num = [c for c in d.columns if c != "y"]
        d[num] = d[num].fillna(-1)
    for name, d in [("tr", tr), ("va", va), ("te", te)]:
        d.to_pickle(C + f"/{pre}_{name}.pkl")
    log["split"] = [len(tr), len(va), len(te)]; log["features"] = [c for c in tr.columns if c != "y"]
    json.dump(log, open(C + f"/{pre}_log.json", "w"), default=str)
    return log


def edge_strict():
    e = pd.read_csv(C + "/ML-EdgeIIoT-dataset.csv", low_memory=False)
    drop = EDGE_ID + EDGE_STRICT_EXTRA
    log = {"raw": list(e.shape), "removed_cols": drop}
    return clean_split(e.drop(columns=drop + ["Attack_type"]), e.Attack_type, "edges", log)


def ton():
    t = pd.read_csv(C + "/train_test_network.csv", low_memory=False)
    log = {"raw": list(t.shape), "removed_cols": TON_ID}
    return clean_split(t.drop(columns=TON_ID + ["type"]), t["type"], "ton", log)


if __name__ == "__main__":
    for f in (edge_strict, ton):
        L = f(); print({k: v for k, v in L.items() if k != "features"}); print(L["features"])
