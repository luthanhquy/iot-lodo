"""Sample, clean and deduplicate the four NetFlow v2 datasets.

Protocol (paper Sect. 3): two passes per dataset. Pass 1 counts flows per class
(attack family, benign included). Pass 2 samples each class, in chunks, to about
1.2x the cap. Identifier columns are dropped, rows with missing/infinite values
removed, exact duplicates removed, and at most `cap` flows kept per class.

Output: <out_dir>/<NET>.parquet and <out_dir>/data_stats.json (Table 1).
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd

NETS = {  # short name -> regex on the file path
    "UNSW": r"UNSW",
    "ToN": r"ToN|TON",
    "BoT": r"BoT|BOT",
    "CIC": r"CSE-CIC|CIC-IDS|CIC_IDS|IDS2018",
}
ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT",
           "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]  # last two exist only in v3
LABEL, FAMILY = "Label", "Attack"


def find_csv(raw_dir, pattern):
    files = [f for f in glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True)
             if re.search(pattern, os.path.basename(f)) and "v2" in f.lower()]
    if not files:  # fall back: any csv matching the pattern
        files = [f for f in glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True)
                 if re.search(pattern, os.path.basename(f))]
    if len(files) != 1:
        raise SystemExit(f"Expected one CSV for {pattern} in {raw_dir}, found: {files}")
    return files[0]


def prepare(path, cap, seed, chunksize):
    # pass 1: class counts
    counts = {}
    total = 0
    for ch in pd.read_csv(path, usecols=[FAMILY], chunksize=chunksize):
        vc = ch[FAMILY].astype(str).value_counts()
        for k, v in vc.items():
            counts[k] = counts.get(k, 0) + int(v)
        total += len(ch)
    p = {k: min(1.0, 1.2 * cap / v) for k, v in counts.items()}
    # pass 2: chunked sampling
    rng = np.random.default_rng(seed)
    parts = []
    for ch in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        fam = ch[FAMILY].astype(str)
        keep = rng.random(len(ch)) < fam.map(p).to_numpy()
        parts.append(ch.loc[keep])
    df = pd.concat(parts, ignore_index=True)
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    df[FAMILY] = df[FAMILY].astype(str)
    feat = [c for c in df.columns if c not in (LABEL, FAMILY)]
    df[feat] = df[feat].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    n0 = len(df)
    df = df.drop_duplicates()
    dup = n0 - len(df)
    rs = np.random.default_rng(seed + 1)
    idx = []
    for _, ix in df.groupby(FAMILY).indices.items():
        idx.append(ix if len(ix) <= cap else rs.choice(ix, cap, replace=False))
    df = df.iloc[np.sort(np.concatenate(idx))]
    df[LABEL] = df[LABEL].astype(int)
    attack_share = sum(v for k, v in counts.items() if k.lower() != "benign") / total
    stats = dict(file=os.path.basename(path), flows=total, attack_share=attack_share,
                 kept_benign=int((df[LABEL] == 0).sum()), kept_attack=int((df[LABEL] == 1).sum()),
                 duplicates_removed=int(dup), class_counts=counts)
    return df.reset_index(drop=True), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", default="cache")
    ap.add_argument("--cap", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunksize", type=int, default=1_000_000)
    a = ap.parse_args()
    raw = os.path.join(a.data_root, "netflow_v2")
    os.makedirs(a.out_dir, exist_ok=True)
    stats = {}
    for net, pat in NETS.items():
        out = os.path.join(a.out_dir, f"{net}.parquet")
        if os.path.exists(out) and os.path.exists(os.path.join(a.out_dir, f"{net}.json")):
            print(f"[{net}] cached"); stats[net] = json.load(open(os.path.join(a.out_dir, f"{net}.json"))); continue
        path = find_csv(raw, pat)
        print(f"[{net}] {path}")
        df, st = prepare(path, a.cap, a.seed, a.chunksize)
        df.to_parquet(out)
        json.dump(st, open(os.path.join(a.out_dir, f"{net}.json"), "w"), indent=1)
        stats[net] = st
        print(f"[{net}] kept benign={st['kept_benign']} attack={st['kept_attack']} dup={st['duplicates_removed']}")
    json.dump(stats, open(os.path.join(a.out_dir, "data_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
