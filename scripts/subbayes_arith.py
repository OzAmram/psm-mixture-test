"""Sub-Bayesian arithmetic persona mixture (2026-11-30, author's request). The arithmetic mixture sum_s w_s P_s(x) is, per
token, an exact Bayesian posterior over personas given the answer so far. Variant (sub-Bayesian belief model of Bigelow et
al. 2025, arXiv:2511.00617): log pi_t(s) = log w_s + kappa * n^(-alpha) * log P_s(x_<t) + const, n = number of answer tokens
before t; kappa = 1, alpha = 0 is exact Bayes, kappa = 0 a fixed-weight per-token mixture. Persona weights w fixed (the
86-persona Olmo fit; the 8 personas with weight > 0.001). Per-token scores: results/phase4/position_gap (1,200 hold-out
Instruct answers). kappa and alpha fitted by maximum likelihood on half the hold-out questions (seed 0) and scored on the
other half, both ways (2-fold); paired bootstrap over answers (2000, seed 0) for the test-half gain over exact Bayes.
    python scripts/subbayes_arith.py  -> results/phase4/position_gap/subbayes.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
FIT = Path("results/phase4/exp1/instruct_unknown_casual_v1/bases/legacy87"); P = Path("results/phase4/position_gap")
H = np.load(FIT / "holdout_per_answer_A.npz"); nt = H["n_tokens"]; q = H["qidx"]; off = np.concatenate([[0], np.cumsum(nt)])
assert (np.load(P / "rows.npy") == H["rows"]).all()
w = json.load(open(FIT / "fits_A.json"))["arithmetic"]["weights"]; names = list(w); lw = np.log(np.array([w[k] for k in names]) / sum(w.values()))
X = np.stack([np.load(P / f"lp_{k}.npy").astype(np.float64) for k in names])           # (S, P) per-token log P
cum = np.zeros_like(X); n = np.zeros(X.shape[1]); ans = np.repeat(np.arange(len(nt)), nt)
for i in range(len(nt)):
    a, b = off[i], off[i + 1]; cum[:, a:b] = np.concatenate([np.zeros((len(names), 1)), np.cumsum(X[:, a:b], 1)[:, :-1]], 1); n[a:b] = np.arange(b - a)
def tok_lp(kappa, alpha):
    f = np.where(n > 0, kappa * np.power(np.maximum(n, 1), -alpha), 0.0); L = lw[:, None] + f[None] * cum
    return logsumexp(L + X, 0) - logsumexp(L, 0)
per_ans = lambda lp: np.bincount(ans, weights=lp, minlength=len(nt))
rng = np.random.default_rng(0); qs = np.unique(q); rng.shuffle(qs); halfA = set(qs[: len(qs) // 2]); inA = np.array([x in halfA for x in q])
exact, fixed = per_ans(tok_lp(1, 0)), per_ans(tok_lp(0, 0))
print(f"check: exact-Bayes per-token sum vs fit file, max |diff| per answer {np.abs(exact - H['arithmetic_mixture']).max():.3f} (8 stored weights vs all)")
res = {"folds": []}; B = 2000
for fit_m, name in [(inA, "fit A, test B"), (~inA, "fit B, test A")]:
    tm = np.repeat(fit_m, nt)
    obj = lambda p: -tok_lp(p[0], p[1])[tm].sum() / tm.sum()
    best = min((minimize(obj, x0, method="L-BFGS-B", bounds=[(0, 50), (-1, 3)]) for x0 in [(1, 0), (0.5, 0.2), (2, 0.2), (5, 0.5)]), key=lambda r: r.fun)
    k, al = best.x; sub = per_ans(tok_lp(k, al)); te = ~fit_m; N = nt[te].sum()
    d = sub[te] - exact[te]; idx = np.where(te)[0]; bs = [ (sub[s] - exact[s]).sum() / nt[s].sum() for s in (rng.choice(idx, len(idx)) for _ in range(B))]
    f = {"fold": name, "kappa": float(k), "alpha": float(al), "test_answers": int(te.sum()),
         "test_logp": {"exact_bayes": float(exact[te].sum() / N), "fixed_mixture": float(fixed[te].sum() / N), "sub_bayes": float(sub[te].sum() / N)},
         "gain_over_exact": float(d.sum() / N), "gain_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    res["folds"].append(f); t = f["test_logp"]
    print(f"{name}: kappa {k:.3f}, alpha {al:+.3f} | test log P/token: exact Bayes {t['exact_bayes']:.4f}, fixed mixture {t['fixed_mixture']:.4f}, sub-Bayes {t['sub_bayes']:.4f} | gain {f['gain_over_exact']:+.4f} [{f['gain_ci'][0]:+.4f}, {f['gain_ci'][1]:+.4f}]")
grid = {f"{k}": float(tok_lp(k, 0).sum() / len(n)) for k in [0, 0.5, 1, 2, 4, 8]}; res["all_answers_kappa_grid_alpha0"] = grid
print("all 1,200 answers, alpha 0, log P/token by kappa:", {k: round(v, 4) for k, v in grid.items()})
(P / "subbayes.json").write_text(json.dumps(res, indent=1)); print("->", P / "subbayes.json")
