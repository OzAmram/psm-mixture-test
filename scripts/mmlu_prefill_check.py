"""2026-11-25: Olmo 3 Instruct put only 43% of next-token mass on A-D after the prefill "The correct option is" (MMLU math
pilot). Which tokens does it pick, and which prefill makes the letter the next token? 20 questions (seed 1), shift 0.
    python scripts/mmlu_prefill_check.py
"""
import json, random, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmlu_math import question, letter_ids
M = "allenai/Olmo-3-7B-Instruct"; tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval(); LI = letter_ids(tok)
Qs = json.loads(Path("data/mmlu/math_test.json").read_text()); Qs = [Qs[i] for i in random.Random(1).sample(range(len(Qs)), 20)]
for pf in ["The correct option is", "The correct option is **", "The correct option is (", "Answer:", "The answer is"]:
    mass, top = [], {}
    for q in Qs:
        s = tok.apply_chat_template([{"role": "user", "content": question(q["question"], q["choices"])}], add_generation_prompt=True, tokenize=False) + pf
        with torch.no_grad(): p = torch.softmax(model(**tok(s, return_tensors="pt", add_special_tokens=False).to("cuda")).logits[0, -1].float(), -1)
        mass.append(sum(float(p[ids].sum()) for ids in LI))
        for v, i in zip(*p.topk(5)): t = tok.decode([int(i)]); top[t] = top.get(t, 0) + float(v) / len(Qs)
    print(f"{pf!r:32s} letter mass {sum(mass)/len(mass):.3f}  top: " + ", ".join(f"{k!r} {v:.2f}" for k, v in sorted(top.items(), key=lambda x: -x[1])[:6]), flush=True)
