#!/bin/bash
# 2026-11-30: Qwen soft-context sweep, L 512 seed 2 diverged in epoch 1 (train NLL 3.83, hold-out -4.17 at the end; seeds 0/1
# -0.900/-0.892). Run kept on record; seed 3 run as its replacement, same recipe. One pod, stops itself.
cd /workspace/psm-mixture-test; say() { echo "$(date '+%F %T') $*"; }
for t in $(seq 72); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break; timeout 300 tail -f /dev/null; done
[ -z "$id" ] && { say "no pod"; exit 1; }; say "pod $id"; S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done
o=results/phase4/qwen/lensweep/L512_lr5e-3_s3
$S "cd /workspace/psm-mixture-test && source env.sh >/dev/null && python scripts/prompt_tune_base.py --model Qwen/Qwen2.5-7B --rows results/phase4/qwen/rows/qwen_instruct_unknown_casual_v1.jsonl --holdout-qids results/phase4/exp1/basis_test_qids.json --L 512 --epochs 6 --lr 5e-3 --batch 8 --max-len 192 --seed 3 --n-sample-questions 0 --out $o > $o.log 2>&1"
[ -f $o/result.json ] && say "done: $(grep 'best epoch by validation' $o.log)" || say "FAILED"; sudo gpu-launch stop $id
