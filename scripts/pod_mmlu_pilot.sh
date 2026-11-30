#!/bin/bash
# 2026-11-25: launch a gpu1 pod when a slot frees up (retry every 5 min, up to 3 h), run the 100-question MMLU math pilot on
# it, then stop the pod.   setsid nohup bash scripts/pod_mmlu_pilot.sh > logs/pod_mmlu_pilot.out 2>&1 < /dev/null &
cd /workspace/psm-mixture-test; say() { echo "$(date '+%F %T') $*"; }
for t in $(seq 36); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
[ -z "$id" ] && { say "no pod slot within 3 h; giving up"; exit 1; }; say "started $id"
S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done; say "ssh up"
$S "cd /workspace/psm-mixture-test && source env.sh >/dev/null && python scripts/mmlu_math.py --n 100 --seed 0 --out results/phase4/mmlu_math/pilot.json" > logs/mmlu_pilot.log 2>&1 && say "pilot done" || say "pilot FAILED"
say "stopping $id"; sudo gpu-launch stop $id
