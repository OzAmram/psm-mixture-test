"""Sub-Bayesian arithmetic persona mixture with REFITTED weights, on the 86-persona basis (legacy87, 87 contexts) and the
maximal basis (all, 721 contexts) (2026-11-30, author). Per-token model:
    P(x_t | x_<t) = sum_s pi_t(s) P_s(x_t | x_<t),   log pi_t(s) = log w_s + kappa * n^-alpha * log P_s(x_<t) + const
(n = answer tokens before t; kappa 1, alpha 0 = the arithmetic mixture, exact Bayes; kappa 0 = fixed per-token mixture).
Weights w (softmax of free logits), kappa and alpha fitted by maximum likelihood on the fit-half answers (L-BFGS, torch,
float64; start: exact-Bayes EM weights); hold-out = the 1,200 test answers. Also a kappa grid (alpha 0) with w refitted at
each kappa. Paired bootstrap over hold-out answers (2000, seed 0) for differences to exact Bayes with refitted weights.
Per-token scores: results/phase4/pertoken/instruct_unknown_casual_v1 (scripts/pertoken_score.py).
    python scripts/subbayes_full.py   -> results/phase4/pertoken/subbayes_full.json
"""
import json
from pathlib import Path
import numpy as np, torch
P = Path("results/phase4/pertoken/instruct_unknown_casual_v1"); B = Path("results/phase4/exp1/instruct_unknown_casual_v1/bases")
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
off = np.load(P / "offsets.npy"); is_test = np.load(P / "is_test.npy"); nt = np.diff(off); ans = np.repeat(np.arange(len(nt)), nt)
n = np.concatenate([np.arange(t) for t in nt]); tt = torch.tensor(np.repeat(is_test, nt))


def load(ctxs):
    X = np.stack([np.load(P / f"lp_{c}.npy").astype(np.float64) for c in ctxs]); cum = np.zeros_like(X)
    for i in range(len(nt)):
        a, b = off[i], off[i + 1]; cum[:, a + 1:b] = np.cumsum(X[:, a:b - 1], 1)
    return torch.tensor(X), torch.tensor(cum)


def tok_lp(X, cum, theta, kappa, alpha):
    lw = torch.log_softmax(theta, 0)[:, None]; nn = torch.tensor(n, dtype=torch.float64)
    f = torch.where(nn > 0, kappa * torch.clamp(nn, min=1) ** (-alpha), torch.zeros(()))
    L = lw + f[None] * cum; return torch.logsumexp(L + X, 0) - torch.logsumexp(L, 0)


def fit(X, cum, theta0, kappa=None, alpha=None, iters=200):
    """maximise fit-half log-likelihood over theta (and kappa/alpha when None)."""
    th = theta0.clone().requires_grad_(True); free = []
    lk = torch.tensor(0.0, requires_grad=kappa is None); al = torch.tensor(0.0, requires_grad=alpha is None)
    params = [th] + ([lk] if kappa is None else []) + ([al] if alpha is None else [])
    opt = torch.optim.LBFGS(params, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)
    m = ~tt
    def closure():
        opt.zero_grad(); k = torch.exp(lk) if kappa is None else torch.tensor(float(kappa)); a = al if alpha is None else torch.tensor(float(alpha))
        loss = -tok_lp(X, cum, th, k, a)[m].mean(); loss.backward(); return loss
    opt.step(closure)
    k = float(torch.exp(lk)) if kappa is None else float(kappa); a = float(al) if alpha is None else float(alpha)
    return th.detach(), k, a


def em_exact(X):
    """exact-Bayes (sequence-level) EM weights on the fit half, as the original arithmetic fit."""
    Ls = np.stack([np.bincount(ans, weights=X[s].numpy(), minlength=len(nt)) for s in range(X.shape[0])], 1)[~is_test]
    w = np.full(X.shape[0], 1 / X.shape[0])
    for _ in range(500):
        r = np.log(w)[None] + Ls; r = np.exp(r - r.max(1, keepdims=True)); r /= r.sum(1, keepdims=True); w = r.mean(0) + 1e-12; w /= w.sum()
    return torch.tensor(np.log(w))


res = {}; rng = np.random.default_rng(0); te_idx = np.where(is_test)[0]; boots = [rng.choice(te_idx, len(te_idx)) for _ in range(2000)]
for basis in ["legacy87", "all"]:
    ctxs = json.load(open(B / basis / "fits_A.json"))["contexts"]; stored = json.load(open(B / basis / "fits_A.json"))["holdout"]["arithmetic mixture"]["logp"]
    X, cum = load(ctxs); th0 = em_exact(X); out = {"n_contexts": len(ctxs), "stored_arithmetic_holdout": stored, "grid": {}}
    per = lambda th, k, a: np.bincount(ans, weights=tok_lp(X, cum, th, torch.tensor(float(k)), torch.tensor(float(a))).detach().numpy(), minlength=len(nt))
    hold = lambda pa: float(pa[is_test].sum() / nt[is_test].sum())
    base = per(th0, 1, 0); out["exact_bayes_em_weights_holdout"] = hold(base)
    print(f"\n[{basis}] {len(ctxs)} contexts; exact Bayes, EM weights: hold-out {hold(base):.4f} (stored fit file {stored:.4f})", flush=True)
    for k in [0, 0.25, 0.5, 1, 2]:
        th, _, _ = fit(X, cum, th0, kappa=k, alpha=0); pa = per(th, k, 0); d = [(pa[s] - base[s]).sum() / nt[s].sum() for s in boots]
        out["grid"][str(k)] = {"holdout": hold(pa), "minus_exact_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "top_weights": {ctxs[j]: round(float(v), 3) for j, v in sorted(enumerate(torch.softmax(th, 0).tolist()), key=lambda x: -x[1])[:5]}}
        g = out["grid"][str(k)]; print(f"  kappa {k:<4} (w refitted): hold-out {g['holdout']:.4f}  vs exact [{g['minus_exact_ci'][0]:+.4f}, {g['minus_exact_ci'][1]:+.4f}]  top {g['top_weights']}", flush=True)
    th, k, a = fit(X, cum, th0); pa = per(th, k, a); d = [(pa[s] - base[s]).sum() / nt[s].sum() for s in boots]
    out["free"] = {"kappa": k, "alpha": a, "holdout": hold(pa), "minus_exact_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    print(f"  free kappa/alpha + w: kappa {k:.3f} alpha {a:+.3f} hold-out {hold(pa):.4f}  vs exact [{out['free']['minus_exact_ci'][0]:+.4f}, {out['free']['minus_exact_ci'][1]:+.4f}]", flush=True)
    res[basis] = out; del X, cum
Path(P.parent / "subbayes_full.json").write_text(json.dumps(res, indent=1)); print("->", P.parent / "subbayes_full.json")
