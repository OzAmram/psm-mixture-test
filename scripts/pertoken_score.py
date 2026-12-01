"""Per-token log P of Olmo 3 Instruct's answers under every context of a persona basis (2026-11-30, author: sub-Bayesian
arithmetic mixture on the 86-persona and the 721-context basis, weights refitted). Answers: the fit-half rows of the
basis fits (questions in fits_A.json "fit_questions"; non-meta answers) and the 1,200 hold-out rows
(holdout_per_answer_A.npz). Scored exactly as phase4_hidden_states.py / position_gap_score.py (full_prompt(header,
question + suffix) and the answer tokenised together; batch_scoring._encode). Each shard first scores the generic header
and checks its hold-out per-answer sums against the fit's stored holdout_nll_generic.npy (stops if max |diff| > 0.5 nats).
Output results/phase4/pertoken/<run>/lp_<context>.npy (float32, all rows concatenated), rows.npy, offsets.npy, is_test.npy.

    python scripts/pertoken_score.py --shard 0/4     (contexts of the 721-context basis, every 4th starting at 0)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from persona_selection.basis import load_family, full_prompt
from persona_selection.batch_scoring import _encode
from persona_selection.mixture import is_meta_response
from position_gap_score import per_token

RUN = "instruct_unknown_casual_v1"; B = Path(f"results/phase4/exp1/{RUN}/bases"); D = Path(f"results/phase1/{RUN}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", default="0/1"); ap.add_argument("--basis", default="all")
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--model", default="allenai/Olmo-3-1025-7B"); a = ap.parse_args()
    k, n = map(int, a.shard.split("/")); fit = json.load(open(B / a.basis / "fits_A.json")); out = Path(f"results/phase4/pertoken/{RUN}"); out.mkdir(parents=True, exist_ok=True)
    hdr = {}
    for f in fit["families"].split(",") + ["generic"]:
        for c in load_family(f): hdr.setdefault(c["name"], c["header"])
    rows = [json.loads(l) for l in open(D / "rows.jsonl")]; suf = json.load(open(D / "config.json"))["args"]["user_suffix"]
    H = np.load(B / "legacy87" / "holdout_per_answer_A.npz"); test = [int(r) for r in H["rows"]]; fq = set(fit["fit_questions"])
    fitr = [i for i, r in enumerate(rows) if r["qidx"] in fq and not is_meta_response(r["response"])]
    R = np.array(fitr + test); is_test = np.array([False] * len(fitr) + [True] * len(test))
    tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    def score(c):
        enc = [_encode(tok, full_prompt(hdr[c], rows[r]["question"] + suf), rows[r]["response"]) for r in R]; assert all(e[0] is not None for e in enc), c
        return per_token(model, [e[0] for e in enc], [e[1] for e in enc], batch=a.batch)
    lp = score("generic"); nt = np.array([len(x) for x in lp])
    off = np.concatenate([[0], np.cumsum(nt)]); ref = np.load(B / "legacy87" / "holdout_nll_generic.npy"); rc = np.concatenate([[0], np.cumsum(H["n_tokens"])])
    assert (nt[is_test] == H["n_tokens"]).all(), "hold-out token counts differ from the fit's"
    got = np.array([x.sum() for x, t in zip(lp, is_test) if t]); want = np.array([-ref[rc[i]:rc[i + 1]].sum() for i in range(len(test))])
    d = np.abs(got - want).max(); print(f"[shard {a.shard}] {len(fitr)} fit + {len(test)} hold-out answers; generic check max |diff| per answer {d:.3f} nats", flush=True)
    assert d < 0.5, "generic per-token scores do not reproduce the fit's stored hold-out scores"
    for name, arr in [("rows", R), ("offsets", off), ("is_test", is_test)]: np.save(out / f"{name}.npy", arr)
    if not (out / "lp_generic.npy").exists(): np.save(out / "lp_generic.npy", np.concatenate(lp).astype(np.float32))
    todo = [c for i, c in enumerate(fit["contexts"]) if i % n == k and c != "generic"]
    for j, c in enumerate(todo):
        f = out / f"lp_{c}.npy"
        if f.exists(): continue
        x = score(c); assert [len(v) for v in x] == list(nt), f"{c}: token counts differ"
        np.save(f, np.concatenate(x).astype(np.float32))
        if j % 20 == 0: print(f"[shard {a.shard}] {j + 1}/{len(todo)} {c}", flush=True)
    print(f"[shard {a.shard}] done ({len(todo)} contexts)", flush=True)


if __name__ == "__main__":
    main()
