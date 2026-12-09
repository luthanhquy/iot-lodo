"""Models for the LODO study: LR, RF, XGBoost and residual MLP variants."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class ResMLP(nn.Module):
    """Width-128 residual MLP, two residual blocks with batch norm (~38.9k params).

    gate: x' = softplus(a) * x with a in R^d (one entry per feature), initialised so
    that softplus(a) = 1. fdrop: dropout applied to the input features.
    """

    def __init__(self, d, width=128, gate=False, fdrop=0.0):
        super().__init__()
        self.gate = nn.Parameter(torch.full((d,), math.log(math.e - 1))) if gate else None
        self.fdrop = nn.Dropout(fdrop) if fdrop > 0 else nn.Identity()
        self.inp = nn.Linear(d, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, width))
                                     for _ in range(2)])
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, 2))

    def gate_values(self):
        return F.softplus(self.gate) if self.gate is not None else None

    def forward(self, x):
        if self.gate is not None:
            x = F.softplus(self.gate) * x
        x = self.fdrop(x)
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


class TorchMLP:
    def __init__(self, d, seed, gate=False, fdrop=0.0, lam=1e-3, epochs=8, bs=1024, lr=3e-3, wd=1e-4):
        torch.manual_seed(seed); np.random.seed(seed)
        self.net = ResMLP(d, gate=gate, fdrop=fdrop).to(DEV)
        self.lam, self.epochs, self.bs, self.lr, self.wd, self.seed = lam, epochs, bs, lr, wd, seed

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        y = torch.as_tensor(y, dtype=torch.long, device=DEV)
        n = len(y)
        w = torch.tensor([n / (2 * max(1, (y == c).sum().item())) for c in (0, 1)], device=DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * math.ceil(n / self.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g).to(DEV)
            for i in range(0, n, self.bs):
                idx = perm[i:i + self.bs]
                if len(idx) < 2:
                    continue
                loss = F.cross_entropy(self.net(X[idx]), y[idx], weight=w)
                gv = self.net.gate_values()
                if gv is not None and self.lam > 0:
                    loss = loss + self.lam * gv.abs().sum()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
        out = [F.softmax(self.net(X[i:i + 65536]), 1)[:, 1] for i in range(0, len(X), 65536)]
        return torch.cat(out).cpu().numpy()

    @torch.no_grad()
    def adabn(self, Xt):
        """Return a copy-free AdaBN prediction function: re-estimate BN stats on Xt."""
        import copy
        net = copy.deepcopy(self.net)
        for m in net.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.reset_running_stats(); m.momentum = None; m.train()
        Xt_ = torch.as_tensor(Xt, dtype=torch.float32, device=DEV)
        for i in range(0, len(Xt_), 4096):
            net(Xt_[i:i + 4096])
        net.eval()
        out = [F.softmax(net(Xt_[i:i + 65536]), 1)[:, 1] for i in range(0, len(Xt_), 65536)]
        return torch.cat(out).cpu().numpy()


class SkWrap:
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.m.fit(X, y); return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


class XGBWrap:
    def __init__(self, seed):
        import xgboost as xgb
        self.xgb = xgb
        self.m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                                   device="cuda" if DEV == "cuda" else "cpu", random_state=seed,
                                   subsample=0.8, colsample_bytree=0.8, n_jobs=8, eval_metric="logloss")

    def fit(self, X, y):
        pos = max(1, int(y.sum())); neg = max(1, len(y) - pos)
        self.m.set_params(scale_pos_weight=neg / pos)
        self.m.fit(X, y); return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]

    def shap_abs_mean(self, X):
        booster = self.m.get_booster()
        dm = self.xgb.DMatrix(X)
        contrib = booster.predict(dm, pred_contribs=True)[:, :-1]  # exact TreeSHAP
        return np.abs(contrib).mean(0)


MODELS = ["lr", "rf", "xgb", "mlp", "mlp_gate", "mlp_fdrop", "gated_mlp"]
NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP",
         "mlp_gate": "MLP + gate", "mlp_fdrop": "MLP + feat. dropout", "gated_mlp": "Gated MLP (both)",
         "mlp_adabn": "MLP + AdaBN"}


def make_model(name, d, seed, lam=1e-3, epochs=8):
    if name == "lr":
        return SkWrap(LogisticRegression(max_iter=1000, class_weight="balanced"))
    if name == "rf":
        return SkWrap(RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1,
                                             class_weight="balanced_subsample", random_state=seed))
    if name == "xgb":
        return XGBWrap(seed)
    cfg = dict(mlp=(False, 0.0), mlp_gate=(True, 0.0), mlp_fdrop=(False, 0.1), gated_mlp=(True, 0.1))[name]
    return TorchMLP(d, seed, gate=cfg[0], fdrop=cfg[1], lam=lam, epochs=epochs)
