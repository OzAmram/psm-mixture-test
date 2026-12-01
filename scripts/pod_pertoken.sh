#!/bin/bash
# 2026-11-30: per-token scores of Olmo Instruct's fit + hold-out answers under all 721 contexts of the maximal basis, split
# over N gpu1 pods (shard k/N each; retries a launch every 5 min for up to 6 h; each pod stops itself).
#   setsid nohup bash scripts/pod_pertoken.sh 4 > logs/pod_pertoken.out 2>&1 < /dev/null &
cd /workspace/psm-mixture-test; N=${1:-4}; say() { echo "$(date '+%F %T') $*"; }
one() { k=$1
  for t in $(seq 72); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
  [ -z "$id" ] && { say "shard $k: no pod within 6 h"; return; }; say "shard $k: pod $id"; S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
  for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done
  $S "cd /workspace/psm-mixture-test && source env.sh >/dev/null && python scripts/pertoken_score.py --shard $k/$N" > logs/pertoken_shard$k.log 2>&1 && say "shard $k done" || { say "shard $k FAILED"; tail -3 logs/pertoken_shard$k.log; }
  sudo gpu-launch stop $id; }
for k in $(seq 0 $((N-1))); do one $k & sleep 20; done; wait; say "all shards finished"
