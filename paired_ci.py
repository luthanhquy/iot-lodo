"""Paired bootstrap CIs over 12 (seed, network) blocks for Table 6 and the gate-strength sweep. Run from the code folder: python paired_ci.py"""
import numpy as np, pandas as pd
R = pd.read_json("results/runs.jsonl", lines=True)
print(R.model.unique(), R[R.exp=="lambda"].lam.unique(), R[R.exp=="lambda"].share.unique(), R[R.exp=="lambda"].norm.unique())
rng = np.random.default_rng(0); B = 10000
def ci(d):
    d = np.asarray(d); idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1); return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), (d > 0).sum(), len(d)
M = R[(R.exp == "main") & (R.share.astype(str) == "0.5")]
P = M.pivot_table(index=["norm", "seed", "target"], columns="model", values="auroc")
pairs = [("gate", "mlp_gate", "mlp"), ("dropout", "mlp_fdrop", "mlp"), ("gate on dropout", "gated_mlp", "mlp_fdrop")]
print(P.columns.tolist())
for norm in ["source", "dn_all", "dn_robust", "dn_benign"]:
    X = P.loc[norm]
    out = []
    for lbl, a, b in pairs:
        if a in X and b in X:
            m, lo, hi, npos, n = ci(X[a] - X[b]); out.append(f"{lbl}: {m:+.3f} [{lo:+.3f},{hi:+.3f}] {npos}/{n}")
    print(norm, " | ".join(out))
# lambda
L = R[(R.exp == "lambda")]
G = R[(R.exp == "main") & (R.model == "gated_mlp") & (R.norm == "dn_benign") & (R.share.astype(str) == "natural")]
A = pd.concat([L, G]); A = A[A.share.astype(str) == "natural"]
Q = A.pivot_table(index=["seed", "target"], columns="lam", values="auroc")
print(Q.mean())
for lam in [1e-4, 1e-3, 1e-2]:
    m, lo, hi, npos, n = ci(Q[lam] - Q[0.0]); print(f"lam {lam}: {m:+.3f} [{lo:+.3f},{hi:+.3f}] {npos}/{n}")
for lam in [1e-3, 1e-2]:
    m, lo, hi, npos, n = ci(Q[lam] - Q[1e-4]); print(f"lam {lam} vs 1e-4: {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
