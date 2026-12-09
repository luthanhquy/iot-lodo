"""Aggregate results/runs.jsonl into the paper's tables (Markdown) + summary.json."""
import argparse, itertools, json, os
import numpy as np
import pandas as pd
from scipy import stats as ss

NETS = ["UNSW", "ToN", "BoT", "CIC"]
NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP",
         "mlp_gate": "MLP + gate", "mlp_fdrop": "MLP + feat. dropout", "gated_mlp": "Gated MLP (both)",
         "mlp_adabn": "MLP + AdaBN"}


def ms(x, d=3):
    x = np.asarray(x, float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{d}f}"


def seed_means(df, metric):
    """Mean over held-out networks per seed -> Series indexed by seed."""
    return df.groupby("seed")[metric].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    R = pd.read_json(os.path.join(a.out, "runs.jsonl"), lines=True)
    L, S = [], {}
    P = lambda *x: L.append(" ".join(str(v) for v in x))

    # ---- Table 1
    st = json.load(open(os.path.join(a.cache, "data_stats.json")))
    P("## Table 1: datasets\n\n| Net | Flows | Attack share | Kept benign | Kept attack | Dupl. removed |\n|---|---|---|---|---|---|")
    for n in NETS:
        s = st[n]; P(f"| {n} | {s['flows']:,} | {100*s['attack_share']:.2f}% | {s['kept_benign']:,} | {s['kept_attack']:,} | {s['duplicates_removed']:,} |")

    main = R[R.exp == "main"]
    # ---- Table 2
    ind = R[R.exp == "indomain"]
    P("\n## Table 2: in-domain (5-fold) vs LODO (natural share, source norm); mean ± std over seeds\n")
    P("| Held-out | XGB in-domain | XGB LODO AUROC | XGB LODO AP | GMLP in-domain | GMLP LODO AUROC | GMLP LODO AP |\n|---|---|---|---|---|---|---|")
    for n in NETS + ["Mean"]:
        row = [n]
        for m in ("xgb", "gated_mlp"):
            if n == "Mean":
                i = ind[ind.model == m].groupby("seed").auroc.mean()
                q = main[(main.model == m) & (main.norm == "source") & (main.share == "natural")]
                row += [ms(i), ms(seed_means(q, "auroc")), ms(seed_means(q, "ap"))]
            else:
                i = ind[(ind.model == m) & (ind.target == n)].auroc
                q = main[(main.model == m) & (main.norm == "source") & (main.share == "natural") & (main.target == n)]
                row += [ms(i), ms(q.auroc), ms(q.ap)]
        P("| " + " | ".join(row) + " |")

    # ---- Table 3 + tests
    P("\n## Table 3: LODO AUROC by attack share (mean over 4 nets; ± std over 3 seeds)\n")
    P("| Norm | Model | 10% | 50% | 90% | natural | range | Friedman p (10/50/90) | Wilcoxon p (10 vs 90) |\n|---|---|---|---|---|---|---|---|---|")
    S["table3"] = {}
    combos = [(n, m) for m in ("xgb", "gated_mlp") for n in ("source", "dn_all", "dn_robust", "dn_benign")] + [("source", "mlp_adabn")]
    for norm, m in combos:
        q = main[(main.norm == norm) & (main.model == m)]
        cells, means = [], []
        for s in ("0.1", "0.5", "0.9", "natural"):
            v = seed_means(q[q.share == s], "auroc"); cells.append(ms(v)); means.append(v.mean())
        piv = q[q.share.isin(["0.1", "0.5", "0.9"])].pivot_table(index=["seed", "target"], columns="share", values="auroc")
        fp = ss.friedmanchisquare(*[piv[c] for c in ("0.1", "0.5", "0.9")]).pvalue if len(piv) > 2 else np.nan
        wp = ss.wilcoxon(piv["0.1"], piv["0.9"]).pvalue if len(piv) > 5 else np.nan
        P(f"| {norm} | {NAMES[m]} | " + " | ".join(cells) + f" | {max(means)-min(means):.3f} | {fp:.2g} | {wp:.2g} |")
        S["table3"][f"{norm}|{m}"] = dict(means=means, range=max(means) - min(means), friedman_p=fp, wilcoxon_p=wp)

    P("\n## Table 3b: LODO average precision (PR-AUC) by share; chance level = attack share\n")
    P("| Norm | Model | 10% (chance .10) | 50% (chance .50) | 90% (chance .90) | natural |\n|---|---|---|---|---|---|")
    for norm, m in combos:
        q = main[(main.norm == norm) & (main.model == m)]
        P(f"| {norm} | {NAMES[m]} | " + " | ".join(ms(seed_means(q[q.share == s], 'ap')) for s in ("0.1", "0.5", "0.9", "natural")) + " |")

    # ---- Table 4
    P("\n## Table 4: all models at 50% share, AUROC (AP); mean ± std over seeds\n")
    P("| Model | source | dn_all | dn_benign |\n|---|---|---|---|")
    for m in ["lr", "rf", "xgb", "mlp", "mlp_gate", "mlp_fdrop", "gated_mlp", "mlp_adabn"]:
        cells = []
        for norm in ("source", "dn_all", "dn_benign"):
            q = main[(main.model == m) & (main.norm == norm) & (main.share == "0.5")]
            cells.append("–" if q.empty else f"{ms(seed_means(q,'auroc'))} ({seed_means(q,'ap').mean():.3f})")
        P(f"| {NAMES[m]} | " + " | ".join(cells) + " |")

    # ---- operator view
    P("\n## Operator view\n")
    for m in ("xgb", "gated_mlp"):
        q = main[(main.model == m) & (main.share == "natural")].groupby("norm").fpr.mean()
        P(f"- {NAMES[m]} FPR at source threshold, natural share: " + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))
    q = main[main.share == "0.5"].groupby(["model", "norm"]).rec_at_1fpr.mean()
    P(f"- max recall@1%FPR at 50% share over all model/norm: {q.max():.3f} ({q.idxmax()})")
    for t in ("CIC", "UNSW"):
        for norm in ("source", "dn_benign"):
            q = main[(main.model == "gated_mlp") & (main.share == "natural") & (main.target == t) & (main.norm == norm)]
            P(f"- gated MLP {norm} on {t}: {ms(q.auroc)}")

    # ---- per-family recall
    P("\n## Per-family recall (gated MLP, dn_all, natural share; mean over seeds)\n")
    q = main[(main.model == "gated_mlp") & (main.norm == "dn_all") & (main.share == "natural")]
    for t in NETS:
        fr = {}
        for d in q[q.target == t].family_recall:
            for k, (r, n) in d.items():
                fr.setdefault(k, []).append(r)
        P(f"- {t}: " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in sorted(fr.items(), key=lambda x: -np.mean(x[1]))))

    # ---- lambda
    lamq = R[(R.exp == "lambda")]
    base = main[(main.model == "gated_mlp") & (main.norm == "dn_benign") & (main.share == "natural")]
    P("\n## Gate strength (gated MLP, dn_benign, natural): " + ", ".join(
        [f"λ={l:g}: {seed_means(lamq[lamq.lam == l], 'auroc').mean():.3f}" for l in sorted(lamq.lam.unique())] +
        [f"λ=1e-3: {seed_means(base, 'auroc').mean():.3f}"]))

    # ---- shortcut
    P("\n## Shortcut test (natural share): with → without TTL/TCP-window\n")
    ns = R[R.exp == "noshortcut"]
    for m in ("xgb", "gated_mlp"):
        for norm in ("source", "dn_benign"):
            a0 = main[(main.model == m) & (main.norm == norm) & (main.share == "natural")]
            a1 = ns[(ns.model == m) & (ns.norm == norm)]
            per = ", ".join(f"{t} {a0[a0.target==t].auroc.mean():.3f}→{a1[a1.target==t].auroc.mean():.3f}" for t in NETS)
            P(f"- {NAMES[m]} {norm}: mean {seed_means(a0,'auroc').mean():.3f} → {seed_means(a1,'auroc').mean():.3f} ({per})")

    # ---- stability
    sp = os.path.join(a.out, "stability.json")
    if os.path.exists(sp):
        stb = json.load(open(sp)); feats = stb.pop("features")
        P("\n## Table 5: cross-network ranking agreement (6 pairs; 95% bootstrap CI over pairs)\n")
        for kind in ("shap", "gate"):
            imp = {n: np.mean([stb[k][kind] for k in stb if k.endswith("|" + n)], 0) for n in NETS}
            rho, jac = [], []
            for x, y in itertools.combinations(NETS, 2):
                rho.append(ss.spearmanr(imp[x], imp[y]).statistic)
                tx = set(np.argsort(-imp[x])[:10]); ty = set(np.argsort(-imp[y])[:10]); jac.append(len(tx & ty) / len(tx | ty))
            rng = np.random.default_rng(0); bs = [np.mean(rng.choice(rho, len(rho))) for _ in range(10000)]
            P(f"- {kind}: Spearman {np.mean(rho):.2f} [{np.percentile(bs,2.5):.2f}, {np.percentile(bs,97.5):.2f}], top-10 Jaccard {np.mean(jac):.2f}; pairs " +
              ", ".join(f"{x}-{y} {r:.2f}" for (x, y), r in zip(itertools.combinations(NETS, 2), rho)))
            for n in NETS:
                P(f"  - top10 {kind} {n}: " + ", ".join(feats[i] for i in np.argsort(-imp[n])[:10]))
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(L) + "\n")
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
