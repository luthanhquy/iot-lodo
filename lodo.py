"""Leave-one-network-out (LODO) experiments for the IoT IDS paper.

Runs (all resumable; results appended to <out>/runs.jsonl):
  main       : 3 seeds x 4 held-out networks x 4 normalizations x 7 models (+ AdaBN),
               each evaluated at the natural attack share and at 10/50/90%  (Tables 3-4, Fig. 1)
  indomain   : 5-fold in-dataset AUROC/AP for XGBoost and the gated MLP     (Table 2)
  lambda     : gate strength sweep (gated MLP, dn_benign, natural share)
  noshortcut : without TTL and TCP-window features (XGBoost, gated MLP; source, dn_benign)
  stability  : per-network SHAP (XGBoost) and gate rankings                (Table 5)
Metrics: AUROC, average precision (PR-AUC), recall at 1% FPR, and F1/FPR/recall at the
threshold that maximizes F1 on 10% held-out SOURCE data. No target label is used.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from models import make_model, MODELS, DEV

NETS = ["UNSW", "ToN", "BoT", "CIC"]
NORMS = ["source", "dn_all", "dn_robust", "dn_benign"]
SHARES = ["natural", 0.1, 0.5, 0.9]
SHORTCUT = ["MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT"]


# ----------------------------------------------------------------------------- data
def load(cache):
    dfs = {n: pd.read_parquet(os.path.join(cache, f"{n}.parquet")) for n in NETS}
    feats = sorted(set.intersection(*[set(c for c in d.columns if c not in ("Label", "Attack")) for d in dfs.values()]))
    nonneg = [f for f in feats if all((d[f] >= 0).all() for d in dfs.values())]
    data = {}
    for n, d in dfs.items():
        X = d[feats].to_numpy(np.float64, copy=True)
        j = [feats.index(f) for f in nonneg]
        X[:, j] = np.log1p(X[:, j])
        data[n] = dict(X=X.astype(np.float32), y=d["Label"].to_numpy(np.int64), fam=d["Attack"].astype(str).to_numpy())
    print(f"{len(feats)} shared features, log1p on {len(nonneg)}")
    return data, feats


def stats(X, kind):
    if kind == "robust":
        mu = np.median(X, 0); q1, q3 = np.percentile(X, [25, 75], axis=0); s = q3 - q1
    else:
        mu = X.mean(0); s = X.std(0)
    s = np.where(s < 1e-6, 1.0, s)
    return mu.astype(np.float32), s.astype(np.float32)


def norm_apply(X, st):
    return (X - st[0]) / st[1]


# ----------------------------------------------------------------------------- metrics
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5


def evaluate(y, p, thr, fam=None):
    fpr, tpr, _ = roc_curve(y, p)
    r1 = float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    out = dict(auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
               prevalence=float(y.mean()), rec_at_1fpr=r1,
               f1=2 * tp / max(1, 2 * tp + fp + fn), fpr=fp / max(1, fp + tn), recall=tp / max(1, tp + fn), n=int(len(y)))
    if fam is not None:
        fr = {}
        for f in np.unique(fam[y == 1]):
            m = (fam == f) & (y == 1)
            fr[str(f)] = [float(pred[m].mean()), int(m.sum())]
        out["family_recall"] = fr
    return out


# ----------------------------------------------------------------------------- splits
def make_splits(data, seed):
    rng = np.random.default_rng(seed)
    sp = {}
    for n, d in data.items():
        ben = np.where(d["y"] == 0)[0]
        cap = rng.choice(ben, int(round(0.10 * len(ben))), replace=False)
        pool = np.setdiff1d(np.arange(len(d["y"])), cap)
        sets = {"natural": pool}
        yp = d["y"][pool]
        A, B = pool[yp == 1], pool[yp == 0]
        for s in SHARES[1:]:
            n_tot = int(min(len(B) / (1 - s), len(A) / s))
            na = int(round(s * n_tot)); nb = n_tot - na
            sets[s] = np.concatenate([rng.choice(A, na, replace=False), rng.choice(B, nb, replace=False)])
        sp[n] = dict(capture=cap, sets=sets)
    return sp


def source_split(data, sources, seed):
    rng = np.random.default_rng(seed + 1000)
    tr, th = {}, {}
    for n in sources:
        y = data[n]["y"]; idx_tr, idx_th = [], []
        for c in (0, 1):
            ix = rng.permutation(np.where(y == c)[0]); k = int(round(0.1 * len(ix)))
            idx_th.append(ix[:k]); idx_tr.append(ix[k:])
        tr[n] = np.concatenate(idx_tr); th[n] = np.concatenate(idx_th)
    return tr, th


def net_stats(data, n, norm, sp, cols):
    X = data[n]["X"][:, cols]
    if norm == "dn_all":
        return stats(X, "mean")
    if norm == "dn_robust":
        return stats(X, "robust")
    if norm == "dn_benign":
        return stats(X[sp[n]["capture"]], "mean")
    raise ValueError(norm)


def build_source(data, sources, tr, th, norm, sp, cols):
    if norm == "source":
        Xtr = np.concatenate([data[n]["X"][tr[n]][:, cols] for n in sources])
        st = stats(Xtr, "mean")
        f = lambda n, ix: norm_apply(data[n]["X"][ix][:, cols], st)
    else:
        sts = {n: net_stats(data, n, norm, sp, cols) for n in sources}
        st = None
        f = lambda n, ix: norm_apply(data[n]["X"][ix][:, cols], sts[n])
    Xtr = np.concatenate([f(n, tr[n]) for n in sources]); ytr = np.concatenate([data[n]["y"][tr[n]] for n in sources])
    Xth = np.concatenate([f(n, th[n]) for n in sources]); yth = np.concatenate([data[n]["y"][th[n]] for n in sources])
    return Xtr, ytr, Xth, yth, st


def target_X(data, t, ix, norm, src_st, sp, cols):
    X = data[t]["X"][ix][:, cols]
    if norm == "source":
        return norm_apply(X, src_st)
    if norm == "dn_all":
        return norm_apply(X, stats(X, "mean"))      # label-free: stats of the very traffic evaluated
    if norm == "dn_robust":
        return norm_apply(X, stats(X, "robust"))
    if norm == "dn_benign":
        return norm_apply(X, net_stats(data, t, "dn_benign", sp, cols))


# ----------------------------------------------------------------------------- runner
class Log:
    def __init__(self, path):
        self.path = path; self.done = set()
        if os.path.exists(path):
            for l in open(path):
                try: self.done.add(json.loads(l)["key"])
                except Exception: pass

    def has(self, key): return key in self.done

    def add(self, rows, key):
        with open(self.path, "a") as f:
            for r in rows:
                r["key"] = key; f.write(json.dumps(r) + "\n")
        self.done.add(key)


def run_lodo(data, feats, log, seeds, exp="main", models=MODELS, norms=NORMS, shares=SHARES,
             drop=(), lam=1e-3, adabn=True, epochs=8):
    cols = [i for i, f in enumerate(feats) if f not in drop]
    for seed in seeds:
        sp = make_splits(data, seed)
        for t in NETS:
            sources = [n for n in NETS if n != t]
            tr, th = source_split(data, sources, seed)
            for norm in norms:
                Xtr = None
                for m in models:
                    key = f"{exp}|{seed}|{t}|{norm}|{m}|{lam}"
                    if log.has(key):
                        continue
                    if Xtr is None:
                        Xtr, ytr, Xth, yth, src_st = build_source(data, sources, tr, th, norm, sp, cols)
                    t0 = time.time()
                    model = make_model(m, len(cols), seed, lam=lam, epochs=epochs).fit(Xtr, ytr)
                    thr = best_f1_threshold(yth, model.predict_proba(Xth))
                    rows = []
                    for s in shares:
                        ix = sp[t]["sets"][s]
                        Xt = target_X(data, t, ix, norm, src_st, sp, cols)
                        r = evaluate(data[t]["y"][ix], model.predict_proba(Xt), thr,
                                     data[t]["fam"][ix] if s == "natural" else None)
                        rows.append(dict(exp=exp, seed=seed, target=t, norm=norm, model=m, share=str(s), lam=lam, **r))
                        if adabn and m == "mlp" and norm == "source":
                            ra = evaluate(data[t]["y"][ix], model.adabn(Xt), thr)
                            rows.append(dict(exp=exp, seed=seed, target=t, norm=norm, model="mlp_adabn", share=str(s), lam=lam, **ra))
                    if hasattr(model, "net") and model.net.gate is not None:
                        rows[0]["gate"] = model.net.gate_values().detach().cpu().tolist()
                    log.add(rows, key)
                    print(f"{key}  auroc(nat)={rows[0]['auroc']:.3f}  {time.time()-t0:.1f}s", flush=True)


def run_indomain(data, feats, log, seeds, models=("xgb", "gated_mlp")):
    for seed in seeds:
        for n in NETS:
            for m in models:
                key = f"indomain|{seed}|{n}|source|{m}"
                if log.has(key):
                    continue
                X, y = data[n]["X"], data[n]["y"]
                skf = StratifiedKFold(5, shuffle=True, random_state=seed)
                p = np.zeros(len(y), np.float64)
                for trn, tst in skf.split(X, y):
                    st = stats(X[trn], "mean")
                    mod = make_model(m, X.shape[1], seed).fit(norm_apply(X[trn], st), y[trn])
                    p[tst] = mod.predict_proba(norm_apply(X[tst], st))
                r = dict(exp="indomain", seed=seed, target=n, norm="source", model=m, share="natural",
                         auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)), prevalence=float(y.mean()))
                log.add([r], key); print(key, f"{r['auroc']:.4f}", flush=True)


def run_stability(data, feats, out, seeds, n_shap=20000):
    path = os.path.join(out, "stability.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for seed in seeds:
        for n in NETS:
            key = f"{seed}|{n}"
            if key in res:
                continue
            X, y = data[n]["X"], data[n]["y"]
            st = stats(X, "mean"); Xn = norm_apply(X, st)
            xgbm = make_model("xgb", X.shape[1], seed).fit(Xn, y)
            rng = np.random.default_rng(seed)
            sub = rng.choice(len(y), min(n_shap, len(y)), replace=False)
            shap = xgbm.shap_abs_mean(Xn[sub]).tolist()
            gm = make_model("gated_mlp", X.shape[1], seed).fit(Xn, y)
            gate = gm.net.gate_values().detach().cpu().tolist()
            res[key] = dict(shap=shap, gate=gate)
            json.dump(dict(res, features=feats), open(path, "w"))
            print("stability", key, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--exps", nargs="+", default=["main", "indomain", "lambda", "noshortcut", "stability"])
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("device:", DEV)
    data, feats = load(a.cache)
    json.dump(feats, open(os.path.join(a.out, "features.json"), "w"))
    log = Log(os.path.join(a.out, "runs.jsonl"))
    if "main" in a.exps:
        run_lodo(data, feats, log, a.seeds, epochs=a.epochs)
    if "indomain" in a.exps:
        run_indomain(data, feats, log, a.seeds)
    if "lambda" in a.exps:
        for lam in (0.0, 1e-4, 1e-2):
            run_lodo(data, feats, log, a.seeds, exp="lambda", models=["gated_mlp"], norms=["dn_benign"],
                     shares=["natural"], lam=lam, adabn=False, epochs=a.epochs)
    if "noshortcut" in a.exps:
        run_lodo(data, feats, log, a.seeds, exp="noshortcut", models=["xgb", "gated_mlp"],
                 norms=["source", "dn_benign"], shares=["natural"], drop=SHORTCUT, adabn=False, epochs=a.epochs)
    if "stability" in a.exps:
        run_stability(data, feats, a.out, a.seeds)


if __name__ == "__main__":
    main()
