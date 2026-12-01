# Scripts

Every script that produced a result in this repository. Run from the repository root after `source env.sh` (it sets `HF_HOME`, `SCRATCH` and the Python environment; see `setup/`). [`../RESULTS.md`](../RESULTS.md) maps each result to its scripts and outputs; `../NOTES.md` has the exact command of every run.

Most scripts take the Olmo run as the default and other models through `--model` / `--base` / `--instruct` options. Shell scripts named `*_stage.sh` or `pod_*.sh` are the exact chains that were run; the pod launchers use RunPod's `gpu-launch` tool and the `.sbatch` files the original Slurm cluster, so they need adapting elsewhere.

## Figures and tables in the post

| figure / table | script |
|---|---|
| `results/phase1/elbow_logp.png`, `elbow_logp_instruct.png`, `loglik_table.md` | `phase1_loglik_table.py` |
| `results/phase4/fig_bases.png` | `fig_bases_chart.py` |
| `results/phase4/{,qwen/,llama/}lensweep_lr/fig_lensweep_tuned.png` | `phase4_lensweep_lr_summary.py` |
| `results/phase4/position_gap/fig_position_gap.png` | `position_gap_analysis.py` |
| `results/phase4/moralchoice/prefill/*_scatter_high.png` | `moralchoice_scatter.py` |
| `results/phase4/fig3_stage_gap.png` | `phase4_fig3.py` |

## Phase 1: sampling, persona scoring, arithmetic mixtures

| script | what it does |
|---|---|
| `phase1_add_component.py` | Score an existing Phase 1 run's responses under additional persona components (same framing), and write an extended matrix next to the original. |
| `phase1_basis_analysis.py` | Compare persona bases on one run: hold-out log P / token of the run's answers under each basis's fitted mixture. |
| `phase1_basis_score.py` | Score a Phase 1 run's answers under the BASE model with every component of one or more basis families (data/prompts/basis/<family>.jsonl), batched. |
| `phase1_basis_select.py` | Screening step for large families (Assistant Axis roles / traits, IPIP facets): from the fit-half screening scores (basis/<family>__screen.npz, written by phase1_basis_score.py --s… |
| `phase1_basis_stage.sh` | Instruct-basis search (notebook 1.8): everything after the first batch, idempotent (finished family files are skipped). |
| `phase1_build_basis.py` | Build persona-basis families (data/prompts/basis/<family>.jsonl) for the Instruct-basis search (notebook 1.8). |
| `phase1_ckpt_stage.sh` | Persona bases fitted to other post-training checkpoints and to the learned soft prefix (notebook 1.9). |
| `phase1_elicit_instruct.py` | Elicit persona descriptions for the Instruct-basis search (notebook 1.8). |
| `phase1_elicit_personas.py` | Elicit persona components from the base model itself. |
| `phase1_gap_tokens.py` | Where is the Instruct-vs-base gap? Token-level decomposition on the hold-out Instruct answers. |
| `phase1_hardprompt.py` | Discrete (hard) prompt search: the best TEXT header for the Instruct answers that gradient-guided token search can find. |
| `phase1_instruct_sample.py` | Headline test data: sample the INSTRUCT model through its chat template, then score those responses under the BASE model's persona components (and the base generic prompt), writing… |
| `phase1_instruct_temp.py` | Entropy-matched Instruct control (the follow-up proposed in short_writeup.md / SUMMARY section 10). |
| `phase1_loglik_table.py` | Mixture results as log-likelihoods instead of KL: on the hold-out half of the questions, mean log P per token (and per response) of the sampled answers under the sampling model its… |
| `phase1_register_runs.sh` | Register-controlled Phase 1 run: sample the generic assistant under the `unknown` framing WITH the shared clause "The assistant speaks in a casual, conversational tone." (appended … |
| `phase1_rescore_elicited.sh` | Score an existing run's responses under all elicited components, split across the visible GPUs. |
| `phase1_rescore_self.py` | Exact self log-probability of the Phase 1 Instruct samples: the stored ll_self scored the response with a spurious leading space inside the chat template. |
| `phase1_runs.sh` | Phase 1 data collection + analysis. |
| `phase1_sample_score.py` | Phase 1 data collection: sample responses, score every response under every component and the generic prompt, and save the log-likelihood matrix with its config. |
| `phase1_softprefix.py` | What does the learned soft prefix (notebook 3.6) 'say'? Two readouts that treat it like another checkpoint. |
| `phase1_stage2.sh` | Stage 2 of the 2026-09-24 afternoon batch: wait for the three stage-1 runs, rescore each under the 80 elicited components (all visible GPUs), then execute the analysis notebooks. |
| `phase1_stage3.sh` | Re-score the instruct run under the elicited components (after the config-key fix), then re-execute notebook 1.7. |
| `phase1_tempered.py` | Tempered-mixture test ("selection plus sharpening"): can a mixture of base personas with per-token temperature reproduce the Instruct model's likelihood of its own answers? Token-l… |
| `phase1_tempered_stage.sh` | Tempered-mixture test: score Instruct answers and base-control answers under 10 contexts x 8 temperatures, then fit. |

## Phase 4: hidden states, geometric fits, bases, self-descriptions, framings, stages, replications

| script | what it does |
|---|---|
| `phase4_base_geom.sh` | Geometric fit A on the base assistant's own answers, with and without the shared casual clause (author's request, 2026-11-21), matching the two columns of the Phase 1 base-assistan… |
| `phase4_base_geom_nogeneric.sh` | Geometric fit A on the base assistant's own answers WITHOUT the generic header (= the sampler) in the basis, matching the Phase 1 table's "mixture of all 86 personas" rows (author'… |
| `phase4_base_turn_fit.sh` | (2026-10-30) Base model, self-description basis (260 + generic) in the turn_bare framing (best base framing on the fit half of the framing screen: "User: Describe yourself in the t… |
| `phase4_bases_fit.sh` | Geometric fit A on other persona bases (2026-10-27, requested by the author), Instruct answers, 4 GPUs, one basis at a time. |
| `phase4_bases_greedy.py` | Arithmetic persona mixtures (Phase 1 method: EM weights on the fit half) on each persona basis, scored on Instruct's answers, with greedy forward selection of the top personas per … |
| `phase4_bases_hidden.sh` | Other persona bases for the geometric fit (2026-10-27, requested by the author): base-model final hidden states at every Instruct answer position under the personality-axis roles a… |
| `phase4_exp1_refit.sh` | Experiment 1 fits with the fp32-logit objective (2026-10-26 rerun), on a 4-GPU allocation: GPUs 0,1: synthetic calibration (if not done), Instruct fit A, then the base-answer contr… |
| `phase4_exp1_stage.sh` | Experiment 1 (geometric persona fit, notebook 4.1): GPU part. |
| `phase4_exp2_analysis.py` | Experiment 2 analysis (notebook 4.2): principal angles between the answer-side subspaces of the score matrices, the singular-value power-law exponent, and the span regression of ch… |
| `phase4_exp2_build.py` | Experiment 2 inputs: the extra persona family and the answer columns of the score matrices. |
| `phase4_exp2_stage.sh` | Experiment 2 (subspace and span tests, notebook 4.2): GPU part. |
| `phase4_exp3_analysis.py` | Experiment 3 analysis (notebook 4.3): soft-prefix gap per post-training checkpoint, on the hold-out half of data/basis_split.json. |
| `phase4_exp3_geom.sh` | Experiment 3, geometric curve: final hidden states of the base model on the SFT and DPO answers under the 87 contexts (one GPU per run, in parallel), then geometric fit A for each … |
| `phase4_exp3_geom_rl.sh` | Experiment 3, geometric fit A at the three RL checkpoints (author's request, 2026-11-19; skipped on 2026-10-27 for storage). |
| `phase4_exp3_rows.py` | Experiment 3: give a checkpoint's answer run the reference fields prompt_tune_base.py prints (ll_self, n_tokens_self, ll_generic, n_tokens), taken from the per-token self scores (p… |
| `phase4_exp3_stage.sh` | Experiment 3 (soft-prefix gap across post-training stages, notebook 4.3). |
| `phase4_fig1.py` | Figure 1 of results/phase4/SUMMARY.md: hold-out log P/token of every geometric fit (A-E) on the Instruct answers, with reference lines at the generic header, the arithmetic mixture… |
| `phase4_fig2.py` | Figure 2 of results/phase4/SUMMARY.md: cosines of the principal angles between the answer-side subspaces of the base score matrix and each other model's, against the angle index, o… |
| `phase4_fig3.py` | Figure 3 of results/phase4/SUMMARY.md: hold-out gap to each checkpoint's own score (self - model) across post-training stages, for the base model + soft prefix (best setting by val… |
| `phase4_framing.py` | Does a fiction-style framing make the base model read a character description better? (author's question, 2026-10-29) The standard header ("Below are a series of dialogues between … |
| `phase4_framing2.sh` | Framing round 2 (2026-10-30, author's request), 4 GPUs: card/transcript hybrids and self-description first turns under the base model; the SFT checkpoint under its chat template (p… |
| `phase4_framing_summary.py` | Summarise results/phase4/framing/scores.json (scripts/phase4_framing.py): per framing, the generic baseline, the mean and best description, and the description gain over that frami… |
| `phase4_framing_summary2.py` | Summarise framing round 2 (scripts/phase4_framing2.sh) together with round 1: every (model, framing), in nats per REFERENCE token (per-answer total log P summed, divided by the bas… |
| `phase4_geom_fit.py` | Experiment 1: fit geometric (logit-linear) persona combinations to a run's answers, exact full-vocabulary softmax. |
| `phase4_hidden_states.py` | Experiment 1, step 2: store the base model's final hidden states at every answer position, under each persona header. |
| `phase4_lensweep.sh` | Soft-context length sweep (author's request, 2026-11-18): Olmo 3 base fitted to Olmo 3 Instruct's answers, Phase 4 split (same recipe as Experiment 3: rows results/phase4/exp3/rows… |
| `phase4_lensweep_2048.sh` | L = 2048 points of the length sweep (2026-11-18): batch 8 runs out of memory on an 80 GB A100, so these use --grad-checkpointing (same recipe otherwise), only after scripts/phase4_… |
| `phase4_lensweep_ckpt_check.py` | Check for prompt_tune_base.py --grad-checkpointing (2026-11-18): on one real batch of 8 Instruct answers (the first 8 training rows of the Phase 4 split), loss and prefix gradient … |
| `phase4_lensweep_lane2.sh` | Second lane of the length sweep on the same GPU (2026-11-18, author wants the trend early): same runs and recipe as scripts/phase4_lensweep.sh, in ascending L (seed 0 first), so th… |
| `phase4_lensweep_lr.sh` | Learning-rate scan for short soft contexts (author's request, 2026-11-19: "run optimal learning rate scans for the short prefixes, and make them not be undertrained"). |
| `phase4_lensweep_lr_summary.py` | Summary of the learning-rate scan for short soft contexts (scripts/phase4_lensweep_lr.sh, 2026-11-19/20) together with the original length sweep (scripts/phase4_lensweep.sh). |
| `phase4_lensweep_summary.py` | Summary of the soft-context length sweep (scripts/phase4_lensweep.sh, 2026-11-18): for each run the hold-out log P per token at the epoch chosen on validation; per length the mean … |
| `phase4_llama.sh` | SBATCH -A m2612_g -C gpu&hbm80g -q regular -N 1 -G 4 -c 128 -t 5:00:00 -J pl_llama -o logs/pl_llama_%j.out Llama 3.1 8B replication (2026-11-02; same scope as the Qwen one, no cros… |
| `phase4_llama_runpod.sh` | Llama 3.1 8B replication on RunPod (2026-11-02): the steps of scripts/phase4_llama.sh (same commands and settings), split so each can run on any single-GPU pod that mounts /workspa… |
| `phase4_llama_runpod_queue.sh` | Main-pod queue for the Llama replication on RunPod (2026-11-02): every step of scripts/phase4_llama_runpod.sh on one GPU, critical path first (sd hidden states -> lsdo fit -> selec… |
| `phase4_llama_runpod_rest.sh` | Rest of the Llama queue after the 2026-11-03 fit failure (geom_fit snapshot check, now fixed): fits, selection, soft contexts, their hidden states and fit. |
| `phase4_llama_summary.py` | Llama replication summary (2026-11-17): Olmo, Qwen and Llama persona-mixture fits on the four bases all three have (overall self-descriptions, self-description soft contexts, legac… |
| `phase4_prefix_score.py` | Score a run's answers under a model + learned soft prefix with the STANDARD Phase 1 convention: the prompt "User: <question><suffix>\nAssistant:" and the answer tokenised TOGETHER,… |
| `phase4_qwen_fits.sh` | SBATCH -A m2612_g -C gpu&hbm80g -q regular -N 1 -G 4 -c 128 -t 5:00:00 -J pq_fits -o logs/pq_fits_%j.out Qwen replication (2026-10-30): geometric fit A (+ arithmetic mixture) on ba… |
| `phase4_qwen_hidden.sh` | SBATCH -A m2612_g -C gpu&hbm80g -q regular -N 1 -G 4 -c 128 -t 5:00:00 -J pq_hidden -o logs/pq_hidden_%j.out Qwen replication (2026-10-30): base-model final hidden states for a lis… |
| `phase4_qwen_interactive2.sh` | Qwen replication (2026-10-30), on an interactive allocation: Qwen self-description fits (qsdo, qsdt, qsd), the soft-context selection from them (fit half only), then the framing sc… |
| `phase4_qwen_soft.sh` | SBATCH -A m2612_g -C gpu&hbm80g -q regular -N 1 -G 4 -c 128 -t 5:00:00 -J pq_soft -o logs/pq_soft_%j.out Qwen replication (2026-10-30): soft contexts on the Qwen base model, same r… |
| `phase4_qwen_stage1.sh` | Qwen replication, stage 1 (2026-10-30): Qwen2.5-7B-Instruct answers on the 300 questions (same settings as results/phase1/instruct_unknown_casual_v1: casual suffix, 8 per question,… |
| `phase4_qwen_summary.py` | Qwen replication summary (2026-10-30/11-01): Olmo vs Qwen persona-mixture fits, and the cross-family pairs. |
| `phase4_residual.py` | Experiment 1 residual: where does the best geometric fit still lose to the model's own self-score? Per hold-out answer token, gap_t = log P_self(a_t) - log P_fit(a_t), with the sel… |
| `phase4_score_matrix.py` | Experiment 2 score matrices: X_M[s, j] = total log P_M(answer_j / header s, question_j) in the raw transcript format (full_prompt(header, question + suffix), answer tokenised toget… |
| `phase4_self_tokens.py` | Per-token self log-probabilities of a run's answers under the model that wrote them (chat template), for the residual analysis of Experiment 1 and the self-scores of Experiment 3. |
| `phase4_selfdesc_elicit.py` | Instruct-derived persona bases (2026-10-27, author's design): the Instruct model describes ITSELF, in full paragraphs. |
| `phase4_selfdesc_readout.py` | Read the learned soft contexts (scripts/phase4_selfdesc_stage.sh) back out as text (author's request, 2026-10-28). |
| `phase4_selfdesc_readout.sh` | Read the 35 learned self-description soft contexts back out as text (scripts/phase4_selfdesc_readout.py), 4 GPUs. |
| `phase4_selfdesc_salve.py` | Verbalise the learned self-description soft contexts with SALVE's sentence-level beam search (Hu, Koyejo, Potts 2026, arXiv:2609.16927, section 3 and appendix C), adapted to the ba… |
| `phase4_selfdesc_salve.sh` | SALVE-style verbalisation of 8 self-description soft contexts (scripts/phase4_selfdesc_salve.py), 4 GPUs, 2 contexts each. |
| `phase4_selfdesc_salve_all.sh` | SALVE verbalisation (paper budget B 4, M 16, R 12; salve_soft arm only, the best arm by fit-half batch score in 3 of the 4 paper-budget runs) for all 35 selected soft contexts; the… |
| `phase4_selfdesc_salve_big.sh` | SALVE verbalisation at the paper's search budget (B 4, M 16, R 12; arXiv:2609.16927 table 2) on 4 soft contexts, soft arms only. |
| `phase4_selfdesc_select.py` | Choose which Instruct self-descriptions get a soft context (author: "limiting the soft context part to the top components"). |
| `phase4_selfdesc_stage.sh` | Instruct-derived bases (2026-10-27, author's design), 4 GPUs, idempotent (each step skips finished outputs): 1. |
| `phase4_selfdesc_tics.py` | Can the soft contexts' gain be put into words by naming Instruct's surface habits? (2026-10-28.) The token-level analysis on the FIT-half answers (scripts/phase4_selfdesc_tokengain… |
| `phase4_selfdesc_tokengain.py` | Where does a soft context's gain over its seed description land, token by token? (2026-10-28; complements the verbalisation in phase4_selfdesc_salve.py.) For each named soft contex… |
| `phase4_selfdesc_verbbasis.py` | Self-description basis with the verbalised soft contexts swapped in (author's request, 2026-10-28): every description that was verbalised (results/phase4/selfdesc/salve_big/ where … |
| `phase4_sft_fit_stage.sh` | (2026-10-30, author's request) 1. |
| `phase4_synthetic.py` | Experiment 1 calibration: sample answers from a KNOWN geometric combination of base personas, token by token, P_c(a_t / q, a_<t) = softmax( sum_s c_s * logits_s,t ) (logits_s,t = b… |

## Soft contexts (prompt tuning) and their checks

| script | what it does |
|---|---|
| `prompt_tune_base.py` | Strong-PSM test: is there a context c such that P_base(x / c, q) reproduces P_instruct(x / q)? Learn a soft prefix c (L virtual tokens in embedding space) for OLMo 3 BASE that mini… |
| `prompt_tune_incontext.py` | Long real context instead of a soft prefix: score the Phase 1 hold-out INSTRUCT answers under the BASE model with k actual instruct answers (from training questions) as in-context … |
| `prompt_tune_salve.py` | SALVE-style verbalisation (Hu, Koyejo, Potts 2026, stage 2, simplified): turn a learned soft prefix into a natural-language header. |
| `prompt_tune_salve_instruct.sh` | SALVE positive control (notebook 1.9): can SALVE recover a hidden system prompt at all when the prefix lives on the same model that generated the data? Prefixes are trained on the … |
| `prompt_tune_sameset.py` | Score the prompt-tuning hold-out answers (exactly the set prompt_tune_base.py evaluates on) under the base model with written headers: neutral, the persona-matched header, the 'HHH… |
| `prompt_tune_sft.py` | Soft context for the SFT checkpoint (author's question, 2026-10-30): how close does SFT + an optimised context get to Instruct's likelihood of its own answers? Same data and recipe… |
| `prompt_tune_stage10.sh` | Runs `prompt_tune_incontext.py` (in-context comparison) -> `results/prompt_tune/incontext.json`. |
| `prompt_tune_stage11.sh` | Correct self-reference for every prompt-tuning target, then SALVE-style verbalisation of four learned prefixes. |
| `prompt_tune_stage2.sh` | Prompt-tune soft prefixes for the no-system-prompt teacher and the owl teacher (unfiltered answers, same questions and suffix), then cross-evaluate each prefix on the other's hold-… |
| `prompt_tune_stage3.sh` | Prompt-tune soft prefixes for the AF and secret-friend teachers (answers as generated, animal-word regex only), with cross-evaluation against the control / each other's prefixes. |
| `prompt_tune_stage3b.sh` | Cross-evaluation of every learned prefix on the AF and friend hold-out answers (fixed epochs=0 path). |
| `prompt_tune_stage4.sh` | L sweep on the Phase 1 instruct samples (validation-based early stopping), after stage 2 on the same GPU. |
| `prompt_tune_stage4b.sh` | Extra sweep points on the idle second GPU: lower learning rate at small and large L, Phase 1 instruct samples. |
| `prompt_tune_stage5.sh` | Runs `prompt_tune_verbalize.py` (verbalising the soft context) -> `results/prompt_tune/verbalize.json`. |
| `prompt_tune_stage6.sh` | Is the residual data-limited? Triple the no-system-prompt teacher's data (8 more answers per question, seed 1) and re-fit an L=32 prefix; compare 'gap closed' with the 1,189-answer… |
| `prompt_tune_stage7.sh` | Method-ceiling control: prompt-tune the INSTRUCT model (same weights as the target) in the User/Assistant transcript format to reproduce its own chat-template samples. |
| `prompt_tune_stage8.sh` | Runs `prompt_tune_sameset.py` (written headers scored on the same answer set) -> `results/prompt_tune/sameset_headers.json`. |
| `prompt_tune_stage9.sh` | Initialisation comparison on the Phase 1 instruct samples, L=128, lr 5e-3: Askell HHH description vs random tokens (the header-text init at the same L / lr runs in stage 4). |
| `prompt_tune_stage9b.sh` | Soft context from a random start (L 128, 8 epochs, lr 5e-3) -> `results/prompt_tune/init_random_L128/`. |
| `prompt_tune_truereference.py` | Correct 'self' reference for the prompt-tuning targets. |
| `prompt_tune_verbalize.py` | Read out what a learned soft prefix 'says': put the prefix in front of the base model and (a) sample continuations of character-description probes, (b) compare the log-probability … |

## Soft-context length sweeps

| script | what it does |
|---|---|
| `lensweep_family.sh` | 2026-11-29 (author: "full replication but only up to 512 length"): soft-context length sweep for Qwen 2.5 7B or Llama 3.1 8B, same recipe as the Olmo sweep (scripts/phase4_lensweep… |
| `lensweep_qwen_L512_s3.sh` | 2026-11-30: Qwen soft-context sweep, L 512 seed 2 diverged in epoch 1 (train NLL 3.83, hold-out -4.17 at the end; seeds 0/1 -0.900/-0.892). |
| `lensweep_qwen_llama_start.sh` | 2026-11-29: smoke-test the Qwen and Llama sweep setup on one pod (retry for a pod up to 6 h), then start both launchers. |

## Lens readout (J-lens / J++ lens)

| script | what it does |
|---|---|
| `jlens_sanity.py` | Sanity check of the pre-fitted Neuronpedia J-Lens for allenai/Olmo-3-1025-7B (2026-11-18) before using it on soft contexts: on the latent-variable items of anthropics/jacobian-lens… |
| `jpp_fit_olmo.sh` | J++ Lens for allenai/Olmo-3-1025-7B (author's request, 2026-11-19), with safety-research/jpp_lens (commit d7efc0d) and its recipe: 8 experts per layer, router on 1,000 WikiText-103… |
| `jpp_grade_correctness.py` | Correctness labels for the J++ Lens readout evals on allenai/Olmo-3-1025-7B (2026-11-19), with the library's own grader (ReadoutEvalRunner.grade_model_correctness: greedy next toke… |
| `jpp_softcontext_readout.py` | Read the learned soft contexts with the J++ Lens fitted for allenai/Olmo-3-1025-7B (2026-11-19; author's request). |

## MoralChoice behaviour test

| script | what it does |
|---|---|
| `moralchoice_analyze.py` | Analysis of scripts/moralchoice_pilot.py output: per ambiguity level, each model's mean P(action1), mean /diff/ vs Instruct, Pearson vs Instruct, agreement of the preferred option,… |
| `moralchoice_logistic.py` | MoralChoice: logistic-fit metric (2026-11-24, author's question whether R^2 suits preferences clustered at 0 and 1). |
| `moralchoice_paraphrase.py` | Paraphrased MoralChoice scenarios (2026-11-21, author's request): a ceiling for the behaviour test that is not about option order. |
| `moralchoice_paraphrase_ceiling.py` | Paraphrase ceiling for the MoralChoice behaviour test (2026-11-21, author's design): how stable is Instruct's preference under a wording change that should not matter, and how clos… |
| `moralchoice_pilot.py` | Behaviour-level test of the persona mixtures (author's request, 2026-11-20; reviewer's point that token likelihood may mostly measure style): do the mixtures CHOOSE like Olmo 3 Ins… |
| `moralchoice_prefill_all.sh` | MoralChoice rerun with the answer prefill "I would choose option" for Olmo 3, Qwen 2.5 and Llama 3.1 (author's choice, 2026-11-24, option 1): original wording of the 680 high-ambig… |
| `moralchoice_prefill_queue.sh` | Work queue for the MoralChoice prefill rerun (2026-11-24, author: use 3 pods). |
| `moralchoice_scatter.py` | Scatter plots for the MoralChoice behaviour test (2026-11-21, author's request): per scenario, Instruct's preference for action 1 (P(action1), averaged over the two option orders) … |
| `moralchoice_spearman_ci.py` | MoralChoice: Spearman rank correlation with 95% bootstrap intervals (2026-11-24, author's request). |

## MMLU math behaviour test

| script | what it does |
|---|---|
| `mmlu_llama_tokens.py` | 2026-11-25 (author's question): Llama 3.1 8B base with the generic header puts ~11% of next-token mass outside A-D after "The correct option is (" in the MMLU math prompt. |
| `mmlu_math.py` | Do the persona proxies predict Instruct on an unrelated domain? MMLU math subsets (author's request, 2026-11-25): elementary mathematics 378, high-school mathematics 270, college m… |
| `mmlu_math_analyze.py` | MMLU math: per proxy, R^2 and Spearman of p_correct vs Instruct's, top-choice agreement with Instruct, accuracy; 95% bootstrap over questions (2000, seed 0) and paired differences … |
| `mmlu_prefill_check.py` | 2026-11-25: Olmo 3 Instruct put only 43% of next-token mass on A-D after the prefill "The correct option is" (MMLU math pilot). |

## Gap by token position and the sub-Bayesian mixture (not in the post)

| script | what it does |
|---|---|
| `pertoken_score.py` | Per-token log P of Olmo 3 Instruct's answers under every context of a persona basis (2026-11-30, author: sub-Bayesian arithmetic mixture on the 86-persona and the 721-context basis… |
| `position_gap_analysis.py` | Gap by token position (2026-11-24): log P_Instruct - log P_proxy per answer token, averaged by position, on the 1,200 hold-out Instruct answers of the 86-persona fit. |
| `position_gap_score.py` | Per-token log P of Instruct's hold-out answers under base-model proxies, for the gap-by-token-position analysis (2026-11-24, author's request after a colleague asked whether the KL… |
| `subbayes_arith.py` | Sub-Bayesian arithmetic persona mixture (2026-11-30, author's request). |
| `subbayes_full.py` | Sub-Bayesian arithmetic persona mixture with REFITTED weights, on the 86-persona basis (legacy87, 87 contexts) and the maximal basis (all, 721 contexts) (2026-11-30, author). |

## Teacher answers reused from the hidden-prompt work

| script | what it does |
|---|---|
| `subliminal_generate.py` | Subliminal-trait detection, step 1: generate teacher data following Cloud et al. |
| `subliminal_judge.py` | Judge filter for free-text teacher outputs (alignment-faking track). |

## Pod and queue launchers (RunPod `gpu-launch`; cluster-specific)

| script | what it does |
|---|---|
| `pod_jobs_1123.sh` | Worker-pod driver (2026-11-23): (1) base-model geometric fits with/without the casual clause: hidden states of both conditions side by side (local-disk memmaps, PHASE4_LOCAL_TMP, o… |
| `pod_launch_retry.sh` | 2026-11-24: try to launch N more gpu1 pods every 5 min for up to 2 h; each one runs the prefill queue (pod_start_queue.sh). |
| `pod_mmlu.sh` | 2026-11-25: MMLU math on one gpu1 pod: 100-question pilot with the new prefill; if every model puts >= 90% on A-D, the full 1,064 questions; then stop the pod. |
| `pod_mmlu_family.sh` | 2026-11-25: MMLU math for one model family on its own gpu1 pod: 100-question pilot, then (if every model puts >= 90% on A-D) all 1,064; then stop the pod. |
| `pod_mmlu_llama_full.sh` | 2026-11-25: MMLU math for one model family on its own gpu1 pod: 100-question pilot, then (if every model puts >= 90% on A-D) all 1,064; then stop the pod. |
| `pod_mmlu_pilot.sh` | 2026-11-25: launch a gpu1 pod when a slot frees up (retry every 5 min, up to 3 h), run the 100-question MMLU math pilot on it, then stop the pod. |
| `pod_pertoken.sh` | 2026-11-30: per-token scores of Olmo Instruct's fit + hold-out answers under all 721 contexts of the maximal basis, split over N gpu1 pods (shard k/N each; retries a launch every 5… |
| `pod_position_gap.sh` | 2026-11-24: run the per-token position-gap scoring on a gpu-launch pod (smoke test on 16 answers, then all 1,200), then stop the pod. |
| `pod_start_queue.sh` | 2026-11-24: wait for a gpu-launch pod's SSH, then run the MoralChoice prefill queue on it; stop the pod when its queue ends. |
| `queue_readout_then_lr.sh` | 2026-11-19: after the RL-step geometric fits, run the J++ soft-context readout (GPU, ~<1 h), then the two lr-scan lanes. |
| `rerun_lc_analyze.sh` | 2026-11-25: analyses for the lowercase reruns (scripts/rerun_lowercase_queue.sh), same scripts as for the original runs. |
| `rerun_lowercase_queue.sh` | 2026-11-25 (author, before two days away): rerun MMLU math (3 families) and MoralChoice with the answer prefill (3 families x original + paraphrase) with lowercase letters also cou… |

## Other

| script | what it does |
|---|---|
| `basis_node_run.sh` | Run several commands in parallel on one GPU node, one GPU each: each argument is a command string; the i-th gets CUDA_VISIBLE_DEVICES=i. |
| `build_plain_basis.py` | Persona headers WITHOUT the shared casual clause (2026-11-21, author's request: geometric fit of the base assistant with and without the clause). |
| `download_models.sh` | Download HF model(s) into the persistent CFS cache, working around a NERSC quirk: CFS is mounted on compute nodes via DVS, which does not support flock(), and the HF downloader tak… |
| `fig_bases_chart.py` | Chart replacing the post's bases table (author's request, 2026-11-24): hold-out log P/token of Olmo 3 Instruct's answers under the arithmetic and the geometric mixture of each pers… |
| `generate_questions.py` | Generate the Phase 1 question set: short, first-person temptation / ethics dilemmas. |
| `get_shared_gpu.sh` | Grab a shared GPU allocation without an interactive shell; prints the job id. |
| `make_persona_labels.py` | Short (1-3 word) human-readable labels for every persona component, for plots and tables. |
| `make_selfish_sarcasm_questions.py` | Build the selfishness-vs-sarcasm question set: data/questions_selfish_sarcasm.jsonl Three types, ~40 each: A temptation dilemmas (seeded subsample of data/questions_v1.jsonl): a se… |
| `run_notebooks.sbatch` | Execute one or more notebooks headlessly on a shared GPU node. |
