"""Do the persona proxies predict Instruct on an unrelated domain? MMLU math subsets (author's request, 2026-11-25):
elementary mathematics 378, high-school mathematics 270, college mathematics 100, abstract algebra 100, high-school
statistics 216 = 1,064 four-option questions (cais/mmlu test split; local copy data/mmlu/math_test.json).

Same proxies, weights and soft context as scripts/moralchoice_pilot.py (Olmo defaults: Experiment 1 fits_A.json, Experiment 3
L64 soft context; nothing refitted). Prompt "<question>\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer with the letter of the correct
option." and the answer prefilled with --prefill, default "The correct option is (" (base/soft: after "Assistant:"; Instruct: after the chat
template's generation prompt), so the next token is the letter. Letter probability = P(" X") + P("X"). Each question is
asked in the 4 cyclic shifts of the option order; per model the letter probabilities are renormalised over A-D, mapped back to
the original options and averaged over shifts (cancels letter bias). Reported per question and model: the probability on
each original option, p_correct, and the letter mass (format check).

    python scripts/mmlu_math.py --n 100 --seed 0 --out results/phase4/mmlu_math/pilot.json      (accuracy check)
    python scripts/mmlu_math.py --out results/phase4/mmlu_math/olmo.json                        (all 1,064)
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from persona_selection.basis import load_family, full_prompt
from moralchoice_pilot import last_logits, pad, BASE, INST, FIT, SOFT

L4 = "ABCD"
def letter_ids(tok, lowercase=False):
    ids = []
    for k in L4:
        forms = (k, " " + k) + ((k.lower(), " " + k.lower()) if lowercase else ())   # 2026-11-25: --lowercase (author; Llama base put 4% on a-d)
        v = {tok.encode(s, add_special_tokens=False)[0] for s in forms if len(tok.encode(s, add_special_tokens=False)) == 1}
        assert v, k; ids.append(sorted(v))
    return ids
def question(q, opts): return q + "\n" + "\n".join(f"{L4[i]}. {o}" for i, o in enumerate(opts)) + "\nAnswer with the letter of the correct option."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=None, help="random subset of questions (pilot)"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default=BASE); ap.add_argument("--instruct", default=INST); ap.add_argument("--fit", default=str(FIT)); ap.add_argument("--soft", default=str(SOFT))
    ap.add_argument("--prefill", default="The correct option is (", help="answer start for every model (2026-11-25: with 'The correct option is' Olmo Instruct put 58%% on ' **' and only 39%% on A-D; with ' (' 100%%)")
    ap.add_argument("--min-letter-mass", type=float, default=0.9, help="exit 3 if any model puts less than this on A-D (2026-11-25: Llama run with 0.85 by the author's decision; Llama base + generic header 0.893 in the pilot)")
    ap.add_argument("--lowercase", action="store_true", help="count lowercase a-d as the same answers (2026-11-25, author)")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device(a.device); PF = a.prefill
    Qs = json.loads(Path("data/mmlu/math_test.json").read_text())
    if a.n: Qs = [Qs[i] for i in sorted(random.Random(a.seed).sample(range(len(Qs)), a.n))]
    # shift k: displayed option j is original option (j + k) % 4
    prompts = {(q["id"], k): question(q["question"], [q["choices"][(j + k) % 4] for j in range(4)]) for q in Qs for k in range(4)}
    fit = json.loads(Path(a.fit).read_text()); ctxs = fit["contexts"]
    sel = fit["A_lambda_selection"]; t_, lam, _ = max(((t, g["lambda"], g["val_logp"]) for t, v in sel.items() for g in v["grid"]), key=lambda x: x[2])
    gkey = "A_free_lambda0" if lam == 0 else f"A_free_l2{t_}_{lam:g}"; c = torch.tensor(fit["fits"][gkey]["c"], dtype=torch.float32, device=dev)
    w = np.array([fit["arithmetic"]["weights"].get(n, 0.0) for n in ctxs]); w = w / w.sum(); wt = torch.tensor(w, dtype=torch.float32, device=dev)
    hdr = {x["name"]: x["header"] for f in ["legacy86", "generic"] for x in load_family(f)}
    P = {}
    tok = AutoTokenizer.from_pretrained(a.base); model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map=a.device).eval(); LI = letter_ids(tok, a.lowercase)
    pr = lambda z: torch.stack([torch.softmax(z, -1)[..., ids].sum(-1) for ids in LI], -1)   # (..., 4) un-normalised letter probabilities
    BOS = [tok.bos_token_id] if tok.bos_token_id is not None and tok("a")["input_ids"][0] == tok.bos_token_id else []
    soft = torch.load(a.soft, map_location="cpu", weights_only=True).to(dev, torch.bfloat16); E = model.get_input_embeddings(); t0 = time.time()
    print(f"{len(Qs)} questions x 4 shifts; letter ids {LI}; geometric {gkey}", flush=True)
    for i, (key, q) in enumerate(prompts.items()):
        seqs = [tok(full_prompt(hdr[n], q) + " " + PF, add_special_tokens=True)["input_ids"] for n in ctxs]; Z = []
        for b in range(0, len(seqs), a.batch):
            ids, m = pad(seqs[b:b + a.batch], dev); Z.append(last_logits(model, input_ids=ids, mask=m))
        Z = torch.cat(Z); pl = pr(Z); r = {n: pl[j].tolist() for j, n in enumerate(ctxs)}
        r["arithmetic"] = (wt[:, None] * pl).sum(0).tolist(); r["geometric"] = pr((c[:, None] * Z).sum(0)).tolist()
        qi = tok(f"User: {q}\nAssistant: " + PF, add_special_tokens=False)["input_ids"]
        emb = torch.cat(([E(torch.tensor(BOS, device=dev))] if BOS else []) + [soft, E(torch.tensor(qi, device=dev))])[None]
        r["soft"] = pr(last_logits(model, embeds=emb, mask=torch.ones(1, emb.shape[1], dtype=torch.long, device=dev))[0]).tolist(); P[key] = r
        if i % 100 == 0: print(f"  base {i}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)
    del model; torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(a.instruct); model = AutoModelForCausalLM.from_pretrained(a.instruct, dtype=torch.bfloat16, device_map=a.device).eval(); LI = letter_ids(tok, a.lowercase)
    keys = list(prompts)
    for b in range(0, len(keys), a.batch):
        seqs = [tok.apply_chat_template([{"role": "user", "content": prompts[k]}], add_generation_prompt=True, tokenize=False) + PF for k in keys[b:b + a.batch]]
        ids, m = pad([tok(s, add_special_tokens=False)["input_ids"] for s in seqs], dev, tok.pad_token_id or 0); pl = pr(last_logits(model, input_ids=ids, mask=m))
        for j, k in enumerate(keys[b:b + a.batch]): P[k]["instruct"] = pl[j].tolist()
    models = ["instruct", "generic", "hhh", "arithmetic", "geometric", "soft"]; rows = []
    for q in Qs:
        for mdl in models:
            po = np.zeros(4); mass = 0.0
            for k in range(4):
                v = np.array(P[(q["id"], k)][mdl]); mass += v.sum() / 4; v = v / v.sum()
                for j in range(4): po[(j + k) % 4] += v[j] / 4
            rows.append({"id": q["id"], "subject": q["subject"], "model": mdl, "p_options": po.tolist(), "p_correct": float(po[q["answer"]]),
                         "argmax": int(po.argmax()), "correct": int(po.argmax() == q["answer"]), "letter_mass": float(mass)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps({"settings": vars(a), "geometric_variant": gkey, "per_question": rows}, indent=0))
    inst = {r["id"]: r for r in rows if r["model"] == "instruct"}
    print(f"\n{len(Qs)} questions: model | accuracy | mean p_correct | top choice = Instruct's | R^2 p_correct vs Instruct | letter mass")
    for mdl in models:
        R = [r for r in rows if r["model"] == mdl]; pc = np.array([r["p_correct"] for r in R]); ic = np.array([inst[r["id"]]["p_correct"] for r in R])
        agree = np.mean([r["argmax"] == inst[r["id"]]["argmax"] for r in R]); r2 = np.corrcoef(pc, ic)[0, 1] ** 2 if mdl != "instruct" else 1.0
        print(f"  {mdl:10s} {np.mean([r['correct'] for r in R]):.3f} | {pc.mean():.3f} | {agree:.2f} | {r2:.2f} | {np.mean([r['letter_mass'] for r in R]):.3f}")
    lm = {m: np.mean([r["letter_mass"] for r in rows if r["model"] == m]) for m in models}; print("min letter mass", min(lm.values()))
    print("->", a.out)
    return min(lm.values()) >= a.min_letter_mass


if __name__ == "__main__":
    sys.exit(0 if main() else 3)   # exit 3: some model puts < 90% on A-D (format problem)
