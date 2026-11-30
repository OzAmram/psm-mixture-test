#!/bin/bash
# 2026-11-25: MMLU math for one model family on its own gpu1 pod: 100-question pilot, then (if every model puts >= 90% on A-D)
# all 1,064; then stop the pod. Same proxies as the MoralChoice prefill runs (scripts/moralchoice_prefill_queue.sh).
#   setsid nohup bash scripts/pod_mmlu_family.sh qwen|llama > logs/pod_mmlu_<fam>.out 2>&1 < /dev/null &
cd /workspace/psm-mixture-test; m=$1; say() { echo "$(date '+%F %T') [$m] $*"; }
declare -A ARGS=(
 [qwen]="--base Qwen/Qwen2.5-7B --instruct Qwen/Qwen2.5-7B-Instruct --fit results/phase4/exp1/qwen_instruct_unknown_casual_v1__qwenbase/bases/legacy87/fits_A.json --soft results/phase4/qwen/selfdesc/prefix/generic/prefix.pt"
 [llama]="--base meta-llama/Llama-3.1-8B --instruct meta-llama/Llama-3.1-8B-Instruct --fit results/phase4/exp1/llama_instruct_unknown_casual_v1__llamabase/bases/legacy87/fits_A.json --soft results/phase4/llama/selfdesc/prefix/generic/prefix.pt")
for t in $(seq 36); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
[ -z "$id" ] && { say "no pod within 3 h"; exit 1; }; say "started $id"; S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done; say "ssh up"
R="cd /workspace/psm-mixture-test && source env.sh >/dev/null && python scripts/mmlu_math.py ${ARGS[$m]}"
if $S "$R --n 100 --seed 0 --out results/phase4/mmlu_math/${m}_pilot.json" > logs/mmlu_${m}_pilot.log 2>&1; then
  say "pilot ok; full run"; $S "$R --out results/phase4/mmlu_math/${m}.json" > logs/mmlu_${m}.log 2>&1 && say "full done" || say "full FAILED or low letter mass"
else say "pilot FAILED or low letter mass; not running the full set"; fi
say "stopping $id"; sudo gpu-launch stop $id
