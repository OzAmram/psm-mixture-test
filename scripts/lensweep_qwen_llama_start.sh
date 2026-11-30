#!/bin/bash
# 2026-11-29: smoke-test the Qwen and Llama sweep setup on one pod (retry for a pod up to 6 h), then start both launchers.
cd /workspace/psm-mixture-test; say() { echo "$(date '+%F %T') $*"; }
for t in $(seq 72); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
[ -z "$id" ] && { say "no pod within 6 h"; exit 1; }; say "smoke pod $id"; S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done
ok=1; for f in qwen llama; do $S "cd /workspace/psm-mixture-test && bash scripts/lensweep_family.sh smoke $f" > logs/lensweep_smoke_$f.log 2>&1 || ok=0
  grep -E 'prefix init|epoch 1/1|best epoch' logs/lensweep_smoke_$f.log | cut -c1-200; done
sudo gpu-launch stop $id
[ $ok = 1 ] || { say "smoke FAILED; not launching (see logs/lensweep_smoke_*.log)"; exit 1; }
say "smoke ok; launching"; for f in qwen llama; do setsid nohup bash scripts/lensweep_family.sh launch $f 4 > logs/lensweep_${f}_launch.out 2>&1 < /dev/null & sleep 5; done; say "launchers started"
