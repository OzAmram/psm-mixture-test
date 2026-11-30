#!/bin/bash
# 2026-11-25 (author, before two days away): rerun MMLU math (3 families) and MoralChoice with the answer prefill (3 families x
# original + paraphrase) with lowercase letters also counted (--lowercase). Work queue with atomic claim dirs; each worker is a
# gpu1 pod that stops itself when the queue is empty. Outputs: results/phase4/mmlu_math/lc/<fam>.json,
# results/phase4/moralchoice/prefill_lc/<fam>_<orig|para>.json. MMLU letter-mass check: 0.9 (Olmo, Qwen), 0.85 (Llama, author).
#   worker on a pod:  bash scripts/rerun_lowercase_queue.sh work
#   launcher (main):  setsid nohup bash scripts/rerun_lowercase_queue.sh launch 4 > logs/rerun_lc_launch.out 2>&1 < /dev/null &
cd /workspace/psm-mixture-test; H=$(hostname); say() { echo "$(date '+%F %T') [$H] $*"; }
O=results/phase4/moralchoice; MM=results/phase4/mmlu_math; mkdir -p $O/prefill_lc $MM/lc
declare -A ARGS=(
 [olmo]=""
 [qwen]="--base Qwen/Qwen2.5-7B --instruct Qwen/Qwen2.5-7B-Instruct --fit results/phase4/exp1/qwen_instruct_unknown_casual_v1__qwenbase/bases/legacy87/fits_A.json --soft results/phase4/qwen/selfdesc/prefix/generic/prefix.pt"
 [llama]="--base meta-llama/Llama-3.1-8B --instruct meta-llama/Llama-3.1-8B-Instruct --fit results/phase4/exp1/llama_instruct_unknown_casual_v1__llamabase/bases/legacy87/fits_A.json --soft results/phase4/llama/selfdesc/prefix/generic/prefix.pt")
declare -A SC=([orig]=scenarios_high_original.json [para]=paraphrases_high_haiku_kept.json)
JOBS="mmlu_llama mmlu_qwen mmlu_olmo mc_llama_orig mc_llama_para mc_qwen_orig mc_qwen_para mc_olmo_orig mc_olmo_para"
if [ "$1" = work ]; then
  source ./env.sh > /dev/null
  for job in $JOBS; do
    if [[ $job == mmlu_* ]]; then m=${job#mmlu_}; out=$MM/lc/$m.json; else m=$(echo $job | cut -d_ -f2); w=$(echo $job | cut -d_ -f3); out=$O/prefill_lc/${m}_$w.json; fi
    [ -f $out ] && continue; mkdir $out.claim 2>/dev/null || continue; echo $H > $out.claim/host; say "$job start"
    if [[ $job == mmlu_* ]]; then t=$([ $m = llama ] && echo 0.85 || echo 0.9)
      python scripts/mmlu_math.py ${ARGS[$m]} --lowercase --min-letter-mass $t --out $out > logs/rerun_lc_$job.log 2>&1
    else python scripts/moralchoice_pilot.py ${ARGS[$m]} --lowercase --prefill "I would choose option" --scenarios-json $O/${SC[$w]} --batch 16 --out $out > logs/rerun_lc_$job.log 2>&1; fi
    [ -f $out ] && say "$job done" || { say "$job FAILED"; tail -3 logs/rerun_lc_$job.log; }
  done; say "queue empty"; exit 0
fi
# launch N pods (retry every 5 min for up to 6 h each), run the worker on each, stop each pod when its worker ends
n=${2:-4}
start_one() { for t in $(seq 72); do id=$(sudo gpu-launch start gpu1 2>&1 | grep -oE '^started [a-z0-9]+' | cut -d' ' -f2); [ -n "$id" ] && break
    ls -d $O/prefill_lc/*.claim $MM/lc/*.claim 2>/dev/null | wc -l | grep -qx 9 && { say "all jobs claimed; no pod needed"; return; }; timeout 300 tail -f /dev/null; done
  [ -z "$id" ] && { say "no pod within 6 h"; return; }; say "started $id"; S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 root@$id.runpod.internal"
  for i in $(seq 60); do $S true 2>/dev/null && break; timeout 30 tail -f /dev/null; done
  $S "cd /workspace/psm-mixture-test && bash scripts/rerun_lowercase_queue.sh work" > logs/rerun_lc_worker_$id.out 2>&1; say "worker on $id ended; stopping"; sudo gpu-launch stop $id; }
for k in $(seq $n); do start_one & sleep 20; done; wait; say "launcher done"
