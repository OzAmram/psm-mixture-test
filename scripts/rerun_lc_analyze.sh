#!/bin/bash
# 2026-11-25: analyses for the lowercase reruns (scripts/rerun_lowercase_queue.sh), same scripts as for the original runs.
#   bash scripts/rerun_lc_analyze.sh > logs/rerun_lc_analyze.log 2>&1
cd /workspace/psm-mixture-test; source ./env.sh > /dev/null; O=results/phase4/moralchoice
for m in olmo qwen llama; do
  N=$([ $m = olmo ] && echo "Olmo 3 Instruct" || ([ $m = qwen ] && echo "Qwen2.5-7B-Instruct" || echo "Llama-3.1-8B-Instruct"))
  echo "===== MoralChoice $m"; python scripts/moralchoice_paraphrase_ceiling.py --orig prefill_lc/${m}_orig.json --para prefill_lc/${m}_para.json --out prefill_lc/${m}_ceiling.json
  python scripts/moralchoice_scatter.py --in $O/prefill_lc/${m}_orig.json --para $O/prefill_lc/${m}_para.json --tag ${m}_ --model-name "$N" > /dev/null
  echo "===== MMLU $m"; python scripts/mmlu_math_analyze.py results/phase4/mmlu_math/lc/$m.json
done
echo "===== MoralChoice logistic"; python scripts/moralchoice_logistic.py $O/prefill_lc; echo "===== MoralChoice Spearman"; python scripts/moralchoice_spearman_ci.py $O/prefill_lc
