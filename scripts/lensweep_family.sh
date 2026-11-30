#!/bin/bash
# 2026-11-29 (author: "full replication but only up to 512 length"): soft-context length sweep for Qwen 2.5 7B or Llama 3.1 8B,
# same recipe as the Olmo sweep (scripts/phase4_lensweep.sh: lr 5e-3, 6 epochs, 3 seeds, + lr 2e-2 check at L 1-16; and
# scripts/phase4_lensweep_lr.sh: lr scan at L 1-128), lengths 1..512 only. Answers: results/phase4/<fam>/rows/<fam>_instruct_unknown_casual_v1.jsonl,
# hold-out basis_test_qids.json. Output results/phase4/<fam>/lensweep{,_lr}/.
#   worker (on a pod):  bash scripts/lensweep_family.sh work <fam>
#   launcher (main):    setsid nohup bash scripts/lensweep_family.sh launch <fam> <n_pods> > logs/lensweep_<fam>_launch.out 2>&1 < /dev/null &
#   smoke test (pod):   bash scripts/lensweep_family.sh smoke <fam>
cd /workspace/psm-mixture-test; say() { echo "$(date '+%F %T') [$(hostname)] $*"; }
fam=$2; declare -A MODEL=([qwen]=Qwen/Qwen2.5-7B [llama]=meta-llama/Llama-3.1-8B)
export LSW_MODEL=${MODEL[$fam]} LSW_ROWS=results/phase4/$fam/rows/${fam}_instruct_unknown_casual_v1.jsonl
case $1 in
smoke) source ./env.sh > /dev/null; python scripts/prompt_tune_base.py --model $LSW_MODEL --rows $LSW_ROWS --holdout-qids results/phase4/exp1/basis_test_qids.json \
         --L 2 --epochs 1 --lr 5e-3 --batch 8 --max-len 192 --seed 0 --n-sample-questions 0 --out $SCRATCH/lensweep_smoke_$fam ;;
work)  export LSW_DEADLINE=$(( $(date +%s) + 37800 ))   # 10.5 h
       LSW_OUT=results/phase4/$fam/lensweep LSW_LS="512 256 128 64 32 16 8 4 2 1" bash scripts/phase4_lensweep.sh
       LSW_OUT=results/phase4/$fam/lensweep_lr bash scripts/phase4_lensweep_lr.sh
       say "worker finished" ;;
launch) n=$3; S0="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10"
  slot() { for round in 1 2 3; do
      for t in $(seq 72); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
      [ -z "$id" ] && { say "slot $1: no pod within 6 h"; return; }; say "slot $1 round $round: pod $id"
      for i in $(seq 60); do $S0 root@$id.runpod.internal true 2>/dev/null && break; timeout 30 tail -f /dev/null; done
      $S0 root@$id.runpod.internal "cd /workspace/psm-mixture-test && bash scripts/lensweep_family.sh work $fam" > logs/lensweep_${fam}_worker_$id.out 2>&1
      say "slot $1: worker on $id ended; stopping"; sudo gpu-launch stop $id
      grep -qE "start L=" logs/lensweep_${fam}_worker_$id.out || { say "slot $1: that worker claimed nothing; slot done"; return; }
    done; }
  for k in $(seq $n); do slot $k & sleep 30; done; wait; say "launcher done" ;;
esac
