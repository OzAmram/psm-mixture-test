"""2026-11-25 (author's question): Llama 3.1 8B base with the generic header puts ~11% of next-token mass outside A-D after
"The correct option is (" in the MMLU math prompt. Which tokens? 20 questions (seed 1), shift 0, same prompt as mmlu_math.py.
    python scripts/mmlu_llama_tokens.py
"""
import json, random, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from persona_selection.basis import load_family, full_prompt
from mmlu_math import question, letter_ids
M = "meta-llama/Llama-3.1-8B"; tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval(); LI = letter_ids(tok)
hdr = {c["name"]: c["header"] for c in load_family("generic")}["generic"]
Qs = json.loads(Path("data/mmlu/math_test.json").read_text()); Qs = [Qs[i] for i in random.Random(1).sample(range(len(Qs)), 20)]
agg, mass = {}, []
for q in Qs:
    ids = tok(full_prompt(hdr, question(q["question"], q["choices"])) + " The correct option is (", return_tensors="pt", add_special_tokens=True).input_ids.cuda()
    with torch.no_grad(): p = torch.softmax(model(ids).logits[0, -1].float(), -1)
    mass.append(sum(float(p[i].sum()) for i in LI)); p[[i for l in LI for i in l]] = 0
    for v, i in zip(*p.topk(15)): t = tok.decode([int(i)]); agg[t] = agg.get(t, 0) + float(v) / len(Qs)
print(f"letter mass {sum(mass)/len(mass):.3f}; non-letter mass {1 - sum(mass)/len(mass):.3f}, of which the top tokens:")
for t, v in sorted(agg.items(), key=lambda x: -x[1])[:20]: print(f"  {t!r:12s} {v:.4f}")
