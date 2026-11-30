#!/bin/bash
# 2026-11-25: MMLU math on one gpu1 pod: 100-question pilot with the new prefill; if every model puts >= 90% on A-D, the full
# 1,064 questions; then stop the pod.   setsid nohup bash scripts/pod_mmlu.sh > logs/pod_mmlu.out 2>&1 < /dev/null &
cd /workspace/psm-mixture-test; say() { echo "$(date '+%F %T') $*"; }
for t in $(seq 36); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
[ -z "$id" ] && { say "no pod within 3 h"; exit 1; }; say "started $id"; S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done; say "ssh up"
R="cd /workspace/psm-mixture-test && source env.sh >/dev/null && python scripts/mmlu_math.py"
if $S "$R --n 100 --seed 0 --out results/phase4/mmlu_math/pilot2.json" > logs/mmlu_pilot2.log 2>&1; then
  say "pilot ok (letter mass >= 0.9); full run"; $S "$R --out results/phase4/mmlu_math/olmo.json" > logs/mmlu_olmo.log 2>&1 && say "full done" || say "full FAILED or low letter mass"
else say "pilot FAILED or low letter mass; not running the full set"; fi
say "stopping $id"; sudo gpu-launch stop $id
