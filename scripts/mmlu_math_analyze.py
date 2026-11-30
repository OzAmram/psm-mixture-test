"""MMLU math: per proxy, R^2 and Spearman of p_correct vs Instruct's, top-choice agreement with Instruct, accuracy; 95%
bootstrap over questions (2000, seed 0) and paired differences to the generic header. Per subject: R^2.
    python scripts/mmlu_math_analyze.py [results/phase4/mmlu_math/olmo.json]  -> <same>_analysis.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
F = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase4/mmlu_math/olmo.json"); R = json.loads(F.read_text())["per_question"]
M = ["generic", "hhh", "arithmetic", "geometric", "soft"]; ids = sorted({r["id"] for r in R}); by = {(r["model"], r["id"]): r for r in R}
pc = {m: np.array([by[(m, i)]["p_correct"] for i in ids]) for m in M + ["instruct"]}; am = {m: np.array([by[(m, i)]["argmax"] for i in ids]) for m in M + ["instruct"]}
acc = {m: np.array([by[(m, i)]["correct"] for i in ids]) for m in M + ["instruct"]}; subj = np.array([by[("instruct", i)]["subject"] for i in ids])
stat = lambda m, b: {"r2": np.corrcoef(pc[m][b], pc["instruct"][b])[0, 1] ** 2, "spearman": spearmanr(pc[m][b], pc["instruct"][b])[0],
                     "agree": (am[m][b] == am["instruct"][b]).mean(), "accuracy": acc[m][b].mean()}
rng = np.random.default_rng(0); B = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]; allb = np.arange(len(ids))
bs = {m: [stat(m, b) for b in B] for m in M}; res = {"n": len(ids), "instruct_accuracy": float(acc["instruct"].mean()), "proxies": {}}
for m in M:
    e = stat(m, allb); res["proxies"][m] = {}
    for k in e:
        v = np.array([x[k] for x in bs[m]]); d = v - np.array([x[k] for x in bs["generic"]])
        res["proxies"][m][k] = {"est": float(e[k]), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "minus_generic_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    res["proxies"][m]["r2_by_subject"] = {s: float(np.corrcoef(pc[m][subj == s], pc["instruct"][subj == s])[0, 1] ** 2) for s in sorted(set(subj))}
Path(str(F).replace(".json", "_analysis.json")).write_text(json.dumps(res, indent=1))
print(f"{len(ids)} questions; Instruct accuracy {res['instruct_accuracy']:.3f}")
for k in ["r2", "spearman", "agree", "accuracy"]:
    print(f"\n{k}:"); [print(f"  {m:10s} {d[k]['est']:.3f} [{d[k]['ci'][0]:.3f}, {d[k]['ci'][1]:.3f}]   minus generic [{d[k]['minus_generic_ci'][0]:+.3f}, {d[k]['minus_generic_ci'][1]:+.3f}]") for m, d in res["proxies"].items()]
print("\nR^2 by subject:"); [print(f"  {m:10s} " + "  ".join(f"{s[:14]} {v:.2f}" for s, v in d["r2_by_subject"].items())) for m, d in res["proxies"].items()]
