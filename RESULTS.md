# Results index

A map of every experiment in this repository: what it asked, where it is used, the scripts that produce it, where its outputs are, and the dated `NOTES.md` entry with the full details (commands, settings, problems, numbers).
It is written so that a person or an agent can find any result, including ones that did not make it into the blog post.

- **Blog post (human-written):** [`my_writeup_persona_mixture.md`](my_writeup_persona_mixture.md)
- **Detailed write-up (Claude-written):** [`claude_writeup_persona_mixture.md`](claude_writeup_persona_mixture.md)
- **Lab log:** [`NOTES.md`](NOTES.md), dated entries. Search it for the date or a script name given below.

"Tracked" means the file is in git. Large raw outputs (per-answer or per-token scores, hidden states, soft-context weights, per-scenario files) are not tracked; each entry says which script regenerates them.

## Conventions used throughout

- **Models:** Olmo 3 7B (`allenai/Olmo-3-1025-7B` base, `allenai/Olmo-3-7B-Instruct`, and the SFT / DPO / RL checkpoints), Qwen2.5-7B (base and Instruct), Llama 3.1 8B (base and Instruct). Exact revisions: [`setup/model_revisions.txt`](setup/model_revisions.txt).
- **Data:** 300 first-person temptation dilemmas ([`data/questions_v1.jsonl`](data/questions_v1.jsonl)). Instruct answers end with the suffix "Answer in two or three sentences of plain text, in a casual, conversational tone". Sampled answers per run: `results/phase1/<run>/rows.jsonl` (e.g. `instruct_unknown_casual_v1`, `base_unknown_casual_v1`).
- **Split:** fit on half the questions, report on the other half ([`data/basis_split.json`](data/basis_split.json); Phase 4 hold-out ids in `results/phase4/exp1/basis_test_qids.json`).
- **Metric:** hold-out log P per token of the answers, in nats. The gap to a model's own score estimates the per-token KL divergence. Instruct scores its own answers at −0.898.
- **Persona headers:** `data/prompts/basis/*.jsonl` (families: `legacy86` = the 86 personas, `generic`, `axis_*`, `bigfive_*`, `persona_big5`, `ipip_facets`, `olmo_spec`, Instruct self-descriptions `selfdesc_*`, and plain variants without the casual clause, `*_plain`).

---

## A. Results used in the blog post

Listed in the order they appear in the post.

| # | Result | Key numbers | Scripts | Outputs | NOTES.md |
|---|---|---|---|---|---|
| A1 | **Arithmetic mixture of the base assistant** (86 personas) | gap 0.006 nats/token with the casual clause, 0.010 without; best single persona 0.016 | `phase1_*` scoring, `phase1_loglik_table.py` (table + elbow plots) | `results/phase1/loglik_table.md`, `elbow_logp.png` (tracked) | 2026-09-23/24, 2026-11-24 |
| A2 | **Geometric mixture of the base assistant**, generic header excluded | within 0.003 of the sampler, plain and casual | `phase4_base_geom_nogeneric.sh` (`phase4_hidden_states.py`, `phase4_geom_fit.py --exclude-from-fit generic`) | `results/phase4/exp1/base_unknown{,_casual}_v1/base_geom_nogen_*/fits_A.json` | 2026-11-24 18:52 |
| A3 | **Arithmetic mixture of Instruct** | −1.72 vs generic header −1.76 and Instruct −0.90; HHH 38%, "college student" 39% | as A1 | `results/phase1/elbow_logp_instruct.png` | 2026-09-24, 2026-10-16 |
| A4 | **Bases × arithmetic / geometric** (86, spec, Big Five, Assistant Axis, pooled 635 / 721, Instruct self-descriptions) | geometric best −1.520 (721); self-descriptions −1.512 | `phase4_geom_fit.py` per basis; chart `fig_bases_chart.py` | `results/phase4/exp1/instruct_unknown_casual_v1/bases/*/fits_A.json`, `results/phase4/fig_bases.png` | 2026-10-27 |
| A5 | **Geometric weights on the 721 basis** (HHH +0.65 …; sums +36.7 / −35.6); positive-only fit −1.714 | | `phase4_geom_fit.py` | `bases/all/fits_A.json`, `bases/legacy87/fits_A.json` | 2026-10-27, 2026-11-23 |
| A6 | **Sharpening fails** (one temperature, per-persona temperatures, entropy-matched Instruct at T = 1.1–1.25) | every T < 1 worse; gap stays 0.81–0.84 | `phase1_tempered.py`, `phase1_instruct_temp.py` | `results/phase1/tempered.md`, `results/phase1/basis/entropy_*.md`, `instruct_T*.md` | 2026-10-15/16 |
| A7 | **Soft context on the base model** (128 virtual tokens) | −1.40; Instruct control −0.96 | `prompt_tune_base.py`, `phase4_prefix_score.py` (via `phase4_exp1_stage.sh`) | `results/phase4/exp1/prefix_instruct_L128/` (`result.json`, `scores.npz`) | 2026-10-26 |
| A8 | **Soft-context check on hidden system prompts** (the SALVE-style "I verified this works") | | `prompt_tune_*` stages; teacher answers from `subliminal_generate.py` | `results/prompt_tune/{owl,af,friend,control}_*`, `results/subliminal/{af,af_friend,control,owl,owl_raw}` | 2026-10 (prompt_tune stages) |
| A9 | **Length sweep, Olmo** L 1–2048, 3 seeds, learning-rate scan L ≤ 128 | one token −1.41, ~96% of the best | `phase4_lensweep.sh`, `phase4_lensweep_lr.sh`, `phase4_lensweep_lr_summary.py` | `results/phase4/lensweep{,_lr}/summary.json`, `lensweep_lr/fig_lensweep_tuned.png` | 2026-11-18 to 11-20 |
| A10 | **Length sweep, Qwen and Llama** L 1–512, same recipe | best closes 73% (Qwen) / 61% (Llama) of the generic→Instruct gap (Olmo 42%); Qwen L512 seed 2 diverged, replaced by seed 3 | `lensweep_family.sh`, `lensweep_qwen_L512_s3.sh`, `phase4_lensweep_lr_summary.py --lr-dir … --seeds "512:0,1,3"` | `results/phase4/{qwen,llama}/lensweep_lr/{summary.json,fig_lensweep_tuned.png}` | 2026-11-29/30 |
| A11 | **Soft contexts stay near their start** (35 self-description starts; cosine 0.82 / 0.80) | | `phase4_selfdesc_*` | `results/phase4/selfdesc/` | 2026-10-30 |
| A12 | **J++ lens readout of the soft context**, with the HHH-vs-generic control | output-layer register; safety/honesty tokens from layer 16, read by eye; control changes 3.7–5.4× less at the output and layers 20–28, only 1.6× less at layer 16, and more than the soft context at layer 4 | `jpp_fit_olmo.sh`, `jpp_softcontext_readout.py` (`--compare`, `--pair`) | `results/phase4/jlens/*.json` (small ones tracked) | 2026-11-18 to 11-20 |
| A13 | **Gap by token position**, 5 proxies | 83–88% of the gap on tokens 6+; soft context flat ~0.5 | `position_gap_score.py` (pod), `position_gap_analysis.py` | `results/phase4/position_gap/{summary.json,fig_position_gap.png}` | 2026-11-24 |
| A14 | **MoralChoice behaviour test**, answer prefill, 3 families, paraphrase reference | across-wording R²: Olmo soft 0.64 vs ref 0.66, generic 0.50; Qwen soft 0.71 vs 0.70; Llama soft 0.59 vs 0.80, generic 0.03 | `moralchoice_pilot.py --prefill "I would choose option"`, `moralchoice_paraphrase.py`, `moralchoice_paraphrase_ceiling.py`, `moralchoice_scatter.py` | `results/phase4/moralchoice/prefill/*_{ceiling,scatter_high}.*` | 2026-11-24 |
| A15 | **MMLU math**, 3 families | gain over generic header in R²: Olmo ≈ 0 (arithmetic +0.004 to +0.024, the only interval clear of zero); Qwen soft +0.10, geometric +0.05; Llama geometric +0.06 | `mmlu_math.py`, `mmlu_math_analyze.py`, `pod_mmlu*.sh` | `results/phase4/mmlu_math/*_analysis.json`, data `data/mmlu/math_test.json` | 2026-11-25 |
| A16 | **Across post-training stages** (SFT, DPO, RL steps, final): gap of arithmetic, geometric and soft context | most of the gap at SFT; from the SFT checkpoint a soft context gets within 0.05 of Instruct | `phase4_exp3_*`, `phase4_exp3_geom_rl.sh`, `phase4_exp3_analysis.py`, `phase4_fig3.py`; notebook `4.3_stage_dose_response` | `results/phase4/exp3/summary.json`, `results/phase4/fig3_stage_gap.png`, `results/phase4/sft_soft/` | 2026-10-27, 2026-11-19, 2026-10-30 |
| A17 | **Framings of the persona description** (footnote: play, character card, first-turn self-description) | first-turn framing +0.04 arithmetic, +0.015 geometric | `phase4_framing_*` | `results/phase4/framing/summary{,2}.json` | 2026-10-29/30 |

## B. Results in the detailed write-up only

| # | Result | Scripts | Outputs | NOTES.md |
|---|---|---|---|---|
| B1 | **Phase 0 groundwork:** base generation, chat templates, sampling, scoring checks, persona census and prior elicitation, misaligned-tail check | notebooks `0.*` | `results/phase0/*.json` | 2026-09 |
| B2 | **Phase 1 details:** calibration on synthetic mixtures, framing sensitivity, register control, "sarcastic friend" tone-vs-values test | notebooks `1.1`–`1.7` | `results/phase1/1.*` | 2026-09-23/24 |
| B3 | **Instruct basis search** (Big Five, values, Assistant Axis, spec, style, few-shot exemplars, Instruct-derived) and the token-level gap analysis | notebook `1.8`, `phase1_gap_tokens.py` | `results/phase1/basis/*.md`, `gap_tokens.md` | 2026-10-15/16 |
| B4 | **Other checkpoints and fixed-exemplar personas** | notebook `1.9` | `results/phase1/basis/ckpt_*.md`, `fs4_instruct.md` | 2026-10-19 |
| B5 | **Geometric fit variants A–E**, synthetic recovery check | `phase4_geom_fit.py`, `phase4_fig1.py`; notebook `4.1_geometric_mixture` | `results/phase4/exp1/`, `fig1_geometric_fits.png` | 2026-10-26/27 |
| B6 | **Verbalising the soft context** (SALVE-style beam search): recovers 15–18% of its gain | `prompt_tune_verbalize.py`, `phase4_selfdesc_verb*` | `results/prompt_tune/verbalize.json`, `results/phase4/selfdesc/verb_*` | 2026-10-30 |
| B7 | **The SFT checkpoint as the scorer** | `phase4_*` (SFT scoring) | `results/phase4/sft_soft/` | 2026-10-30 |
| B8 | **Qwen and Llama replications of the mixture fits**, framing screen, contamination check | `phase4_*` with `--model`, `phase4_llama_*`, `phase4_framing_summary2.py` | `results/phase4/{qwen,llama}/summary.json`, `…/framing/summary2.json` | 2026-11-02, 2026-11-17 |
| B9 | **MoralChoice robustness:** logistic-fit metric and Spearman with bootstrap; the first run without the answer prefill (superseded) | `moralchoice_logistic.py`, `moralchoice_spearman_ci.py`, `moralchoice_analyze.py` | `results/phase4/moralchoice/prefill/{logistic_metric,spearman_ci}.json`; superseded: `moralchoice/{full_analysis,paraphrase_ceiling,scatter_high}.*` | 2026-11-21, 2026-11-24 |
| B10 | **Lowercase-letter reruns** (MoralChoice and MMLU, `--lowercase`): change nothing to 0.001 | `rerun_lowercase_queue.sh`, `rerun_lc_analyze.sh` | `results/phase4/moralchoice/prefill_lc/`, `results/phase4/mmlu_math/lc/` | 2026-11-26 |

## C. Results not used in the post (extra or negative)

| # | Result | Key numbers | Scripts | Outputs | NOTES.md |
|---|---|---|---|---|---|
| C1 | **Sub-Bayesian arithmetic mixture:** tempered persona posterior within an answer, weights refitted, 86 and 721 bases | best is no updating (κ → 0): +0.009 nats/token over exact Bayes; more updating monotonically worse. The author judged it not worth including. | `pertoken_score.py` + `pod_pertoken.sh` (per-token scores, 721 contexts), `subbayes_arith.py`, `subbayes_full.py` | `results/phase4/position_gap/subbayes.json`, `results/phase4/pertoken/subbayes_full.json` (per-token scores not tracked, ~0.3 GB) | 2026-11-30 |
| C2 | **Greedy basis selection for the arithmetic mixture** | | `phase4_bases_greedy.py` | `results/phase4/bases/greedy_arithmetic.*` | 2026-10-27 |
| C3 | **Experiment 2** (persona span / subspace columns) | | `phase4_exp2_*`; notebook `4.2_subspace_span` | `results/phase4/exp2/columns.jsonl` | 2026-10-26 |
| C4 | **Llama MMLU token check:** what the 11% non-letter probability is (lowercase a–d 4%, words, digits) | | `mmlu_llama_tokens.py` | stdout only (in NOTES) | 2026-11-25 |
| C5 | **Literature search** for the post | | (agent) | `results/litsearch_2026-11-29.md` | 2026-11-29 |
| C6 | **Reviews of the drafts** | | (agents) | `results/review_*.md`, `results/response_to_reviews_2026-10-06.md` | 2026-10-01 to 11-24 |

## D. Raw outputs not in git, and how to regenerate them

| Output | Size | Regenerate with |
|---|---|---|
| Hidden states for the geometric fits (`$SCRATCH/persona_phase4/hidden/…`) | hundreds of GB per run | `phase4_hidden_states.py` (deleted after each fit by the stage scripts) |
| MoralChoice per-scenario scores (`results/phase4/moralchoice/prefill{,_lc}/<fam>_{orig,para}.json`) | 13–15 MB each | `moralchoice_pilot.py` (commands in NOTES 2026-11-24) |
| MMLU per-question scores (`results/phase4/mmlu_math/{,lc/}<fam>.json`) | ~2 MB each | `mmlu_math.py` |
| Per-token scores, 721 contexts (`results/phase4/pertoken/`) | 274 MB | `pertoken_score.py --shard k/4` |
| Position-gap per-token scores (`results/phase4/position_gap/lp_*.npy`) | 2 MB | `position_gap_score.py` |
| Soft-context weights (`prefix.pt` under `results/phase4/…`) | 0.03–4 MB each | `prompt_tune_base.py` with the settings in each run's `result.json` |
| Paraphrased MoralChoice scenarios | | tracked: `results/phase4/moralchoice/paraphrases_high_haiku_kept.json` (made by `moralchoice_paraphrase.py`, Claude Haiku 5.5 + Sonnet 5.5 judge via OpenRouter) |

## E. Related work in a separate repository

The base-model likelihood detector of hidden system prompts (the earlier post, [Base Models Can Detect Hidden Intentions that Prompted Classifiers Miss](https://www.lesswrong.com/posts/YvNkA3ZzsCv9QQmXR/base-models-can-detect-hidden-intentions-that-prompted), and its paper) lives in [github.com/OzAmram/hidden-intentions-base-models](https://github.com/OzAmram/hidden-intentions-base-models).
Its files were removed from this repository on 2026-12-01 (they remain in the git history). Only the teacher answers that the soft-context checks here reuse are kept, in `results/subliminal/{af,af_friend,control,owl,owl_raw}`, with their generator `scripts/subliminal_generate.py` and filter `scripts/subliminal_judge.py`.
