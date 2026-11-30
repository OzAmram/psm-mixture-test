# Literature search for "Post-Training isn't (Just) Persona Selection" (2026-11-29)

**Bottom line.** Nothing I found does what the post does: fit an Instruct model as a mixture of base-model personas and measure the remaining likelihood gap. So no paper pre-empts the main finding. Three groups of prior work are close enough that a reader will expect them to be cited:

1. **The URIAL token-distribution-shift analysis** (Lin et al. 2023). It found that base and aligned models differ mostly on stylistic tokens and early positions. That bears directly on the post's "Early tokens don't drive the gap" section and on the style confound.
2. **Logit-arithmetic views of fine-tuning.** These are KL-regularised RL as Bayesian inference, emulated fine-tuning and proxy-tuning, and they are the prior art for the geometric mixture.
3. **Theory on the limits of prefix and soft-prompt tuning** (Petrov et al. 2023). It gives an alternative explanation for the soft-context ceiling.

**How I checked.** I checked every arXiv entry below against the arXiv API: title, authors and date match. I opened the LessWrong posts. The summaries come from the abstracts or pages I fetched. Statements marked *(from memory)* describe paper details I did not re-read this session and should be checked before citing.

Line numbers refer to `my_writeup_persona_mixture.md` as of 2026-11-29.

---

## Must cite

### 1. The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning (URIAL)
Bill Yuchen Lin, Abhilasha Ravichander, Ximing Lu, Nouha Dziri et al., 2023. arXiv:2312.01552, https://arxiv.org/abs/2312.01552
- **What it shows:** The authors compared the token distributions of base and aligned models on the aligned model's outputs. On most token positions the two decode nearly identically; most of the shift is on stylistic tokens (discourse markers, safety disclaimers). *(From memory: the shift is also concentrated early in the response.)* A three-example in-context prompt ("URIAL") then aligns base models reasonably well.
- **Where it fits:** "Early tokens don't drive the gap" (lines 345–349); the style confound (lines 359–360 and 443–447); the hand-written headers versus the soft context (lines 262–307).
- **Why it matters:** It is the standard evidence for the "superficial alignment" view, and on the surface it disagrees with the post. The post finds 83–88% of the gap at tokens 6 and later, and a flat gap of about 0.5 for the soft context. The likely reason is the metric: URIAL counts whether the aligned model's top token is in the base model's top tokens, while the post measures the full-distribution log-likelihood gap. The post should say so explicitly. A URIAL-style few-shot header is also an obvious extra base-model proxy that readers will ask about.

### 2. RL with KL penalties is better viewed as Bayesian inference
Tomasz Korbak, Ethan Perez, Christopher L. Buckley, 2022. arXiv:2205.11275, https://arxiv.org/abs/2205.11275
- **What it shows:** KL-regularised RL fine-tuning is equivalent to variational inference toward a target distribution of the form base × exp(reward/β). That is a product-of-experts (geometric) reweighting of the base model, not a selection among its components.
- **Where it fits:** "Geometric Mixtures" (lines 115–140); "Is it just sharpness?" (lines 253–260); Discussion (lines 427–430).
- **Why it matters:** It gives the geometric mixture a theoretical motivation beyond the log-linear and linear-representation argument at lines 118–120. Under KL-regularised RL, the post-trained model is the base distribution reweighted in log space, so a logit-linear form is the natural one and an arithmetic "selection" is not. This supports the post's "constructed, not selected" reading. It also predicts that RL in particular should look geometric, which can be checked against the training-stage results (lines 406–422).

### 3. An Emulator for Fine-Tuning Large Language Models using Small Language Models (emulated fine-tuning)
Eric Mitchell, Rafael Rafailov, Archit Sharma, Chelsea Finn et al., 2023. arXiv:2310.12962, https://arxiv.org/abs/2310.12962
- **What it shows:** The method treats fine-tuning as a log-probability difference that can be moved between models: log p_ft ≈ log p_base_large + (log p_ft_small − log p_base_small). It uses this to separate what pre-training contributes from what fine-tuning contributes.
- **Where it fits:** "Geometric Mixtures" (lines 115–140) and Discussion.
- **Why it matters:** It is the closest prior art to fitting Instruct as a logit-space combination of base-model distributions. It treats post-training as a delta in logit space, which is the same picture as the geometric fit but without restricting the delta to a span of persona logits. It also suggests a useful reference level: how much of the Olmo gap does a "fine-tuning delta" from another model family close?

### 4. Tuning Language Models by Proxy (proxy-tuning)
Alisa Liu, Xiaochuang Han, Yizhong Wang, Yulia Tsvetkov et al., 2024. arXiv:2401.08565, https://arxiv.org/abs/2401.08565
- **What it shows:** Adding the logit difference between a small tuned model and a small untuned model to a large base model recovers most of the large tuned model's performance. *(From memory: the authors also report that the shift falls mainly on stylistic and reasoning tokens.)*
- **Where it fits:** Same as item 3; can be cited together with it.
- **Why it matters:** It is more empirical evidence that the effect of post-training is well approximated by additive logit shifts on the base model. That supports the geometric framing, and it is a natural comparison for how much of the gap a logit-additive correction can close.

### 5. When Do Prompting and Prefix-Tuning Work? A Theory of Capabilities and Limitations
Aleksandar Petrov, Philip H. S. Torr, Adel Bibi, 2023. arXiv:2310.19698, https://arxiv.org/abs/2310.19698
- **What it shows:** Soft prompts and prefixes can be less expressive than full fine-tuning even with the same number of parameters. They cannot change the relative attention pattern over the content; they can only bias attention outputs in a fixed direction. They can elicit skills the model already has but cannot learn genuinely new ones.
- **Where it fits:** The soft-context ceiling (lines 295–307, "a real ceiling to this soft context approach") and the conjecture at line 272.
- **Why it matters:** **This challenges the interpretation.** The ceiling at about 1 virtual token may be a structural limit of prefix conditioning rather than evidence that no conditioning context exists. Both readings, though, mean post-training changes something a context cannot reach, so the anti-strong-PSM conclusion holds and arguably gets sharper. The post should cite it and say which reading it favours. Two observations in the post fit the theory well: one token already gives 96% of the gain, and the updates point the same way across 35 starting points (lines 301 and 314). Both look like a fixed bias direction.
- **Companion paper (nice to have):** Wang, Chauhan, Wang, Hsieh, "Universality and Limitations of Prompt Tuning", 2023. arXiv:2305.18787, https://arxiv.org/abs/2305.18787

### 6. Base Models Know How to Reason, Thinking Models Learn When
Constantin Venhoff, Iván Arcuschin, Philip Torr, Arthur Conmy et al., 2025. arXiv:2510.07364, https://arxiv.org/abs/2510.07364
- **What it shows:** The authors introduce "constructive model diffing": they rebuild the difference between a base and a fine-tuned model from interpretable components. These are steering vectors that trigger a behaviour in the base model, plus a classifier that decides when each one should fire. Across nine base/thinking pairs, hybrid models recover roughly 76% of the fine-tuned performance gap.
- **Where it fits:** "Persona Mixture Models" (the routing function, lines 62–82); Discussion (line 439, "Steering vectors ... might be more effective"); split personas (lines 476–477).
- **Why it matters:** **It comes closest to pre-empting the method**, but in a different domain (reasoning, not personas). It is the same idea of base-model components plus a context-dependent router, built from steering vectors instead of text descriptions. Its finding (base models already have the mechanisms, post-training learns when to use them) is the reasoning analogue of strong PSM, so it contrasts usefully with the post's result. It also implements the "steering-vector basis" the post proposes as future work.

### 7. Conditioning, Prompts, and Fine-Tuning (LessWrong), and Conditioning Predictive Models
- Adam Jermyn, 17 Aug 2022. https://www.lesswrong.com/posts/chevXfQmRYrTZnj8r/conditioning-prompts-and-fine-tuning (page fetched)
- Evan Hubinger, Adam Jermyn, Johannes Treutlein, Rubi Hudson et al., "Conditioning Predictive Models: Risks and Strategies", 2023. arXiv:2302.00805, https://arxiv.org/abs/2302.00805
- **What they show:** Jermyn argues that fine-tuning can in principle implement any conditional on the output, while prompting can only fix known tokens. Some conditionals can therefore only be reached by fine-tuning. The Hubinger et al. report treats SFT and KL-regularised RL as ways of extracting conditionals, and admits it is unclear when RLHF is conditioning versus "something more complicated".
- **Where they fit:** "'Fine-tuning = conditioning'?" (lines 262–272).
- **Why they matter:** They are the prior alignment-community statements of the conjecture the post formalises. The post's soft-context experiment is essentially an empirical test of the open question they leave. This audience will expect them to be cited.

### 8. Simulator and role-play framings (cite as a group)
- janus, "Simulators", LessWrong, 2022. https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators (found by search; not opened)
- Murray Shanahan, Kyle McDonell, Laria Reynolds, "Role-Play with Large Language Models", 2023. arXiv:2305.16367, https://arxiv.org/abs/2305.16367
- Jacob Andreas, "Language Models as Agent Models", 2022. arXiv:2212.01681, https://arxiv.org/abs/2212.01681
- **What they show:** The language model is a simulator of many simulacra or characters. Shanahan et al. describe the model as holding a superposition of characters, consistent with the dialogue so far. Andreas formalises the model as inferring a latent agent (beliefs and goals) from context and predicting conditional on it, which is exactly the arithmetic mixture P(x|c) = Σ P(s|c) P_s(x|c).
- **Where they fit:** Introduction and "Persona Mixture Models" (lines 62–75); the "simulator" remark (lines 461–462).
- **Why they matter:** The post's mixture formula is the Andreas/Shanahan picture made quantitative. Janus notes that fine-tuning "increases the likelihood that particular simulacra are instantiated ... but doesn't really change which simulacra are accessible" (quoted from a search summary; not checked against the post). That is the strong-PSM claim the post tests. Citing these sets up the strong-PSM view as a long-standing hypothesis, not a strawman.

### 9. Persona Vectors, and Persona Features Control Emergent Misalignment
- Runjin Chen, Andy Arditi, Henry Sleight, Owain Evans et al., "Persona Vectors: Monitoring and Controlling Character Traits in Language Models", 2025. arXiv:2507.21509, https://arxiv.org/abs/2507.21509
- Miles Wang, Tom Dupré la Tour, Olivia Watkins, Alex Makelov et al., "Persona Features Control Emergent Misalignment", 2025. arXiv:2506.19823, https://arxiv.org/abs/2506.19823
- **What they show:** Traits such as evil or sycophancy correspond to linear directions in activations, and these can monitor and steer behaviour. In Wang et al., a "misaligned persona" feature (found with sparse autoencoders) mediates emergent misalignment.
- **Where they fit:** Lines 343 ("perhaps mech. interp. based methods would be more effective") and 439 ("Steering vectors ..."); the emergent-misalignment motivation at line 12.
- **Why they matter:** They are the obvious activation-space persona basis that the post proposes as future work. Wang et al. is also the strongest existing evidence *for* a persona-feature reading of post-training effects.

### 10. A General Language Assistant as a Laboratory for Alignment
Amanda Askell, Yuntao Bai, Anna Chen, Dawn Drain et al., 2021. arXiv:2112.00861, https://arxiv.org/abs/2112.00861
- **What it shows:** It introduces the HHH prompt and context distillation (fine-tuning a model to behave as if a prompt were present).
- **Where it fits:** Line 155 ("Askell's original HHH assistant description", currently uncited) and line 267 ("many post-training methods utilize context distillation").
- **Why it matters:** It is the source of both the HHH persona and context distillation, which the post names but does not cite. The more general method is Snell, Klein, Zhong, "Learning by Distilling Context", 2022, arXiv:2209.15189, https://arxiv.org/abs/2209.15189 (nice to have).

---

## Nice to have

### 11. Measuring the Assistant's Harmlessness Preferences on the User Turn (concurrent)
Jord Nguyen, 2026. arXiv:2609.23935, https://arxiv.org/abs/2609.23935
- **What it shows:** A preference for harmless over harmful tasks is near zero in base models, emerges during post-training and grows with scale. It also shows up in the model's predictions of the *user's* turn. The author argues this means post-training "does not merely install a shallow assistant persona".
- **Where it fits:** Discussion (lines 427–436); the J++ lens finding of "harmless" and "safety" concepts (lines 333 and 342).
- **Why it matters:** It is independent concurrent evidence for the same conclusion, from a different measurement.

### 12. Interpreting soft prompts (cite as a group)
- Daniel Khashabi, Shane Lyu, Sewon Min, Lianhui Qin et al., "Prompt Waywardness: The Curious Case of Discretized Interpretation of Continuous Prompts", 2021. arXiv:2112.08348, https://arxiv.org/abs/2112.08348. A soft prompt can solve a task while its nearest-token projection reads as arbitrary or even contradictory text.
- Dana Ramati, Daniela Gottesman, Mor Geva, "Eliciting Textual Descriptions from Representations of Continuous Prompts" (InSPEcT), 2024. arXiv:2410.11660, https://arxiv.org/abs/2410.11660. A Patchscopes-style readout of soft-prompt representations during inference gives task descriptions that become more faithful as task performance improves.
- Pitipat Kongsomjit, Suryansh Goyal, Jacob Whitehill, "Learning to Translate from Soft to Hard LLM Prompts", 2026. arXiv:2605.27642, https://arxiv.org/abs/2605.27642. A trained translator turns soft prompts into text; the text versions keep about 32% of the soft prompt's performance.
- **Where they fit:** "Interpreting the soft context" (lines 309–343), which says "I was not able to find an elicitation method that worked well".
- **Why they matter:** Waywardness explains why the soft context can be "off manifold" and still effective (lines 311–314). InSPEcT is an established readout method the author could try or mention next to the J++ lens. The 32% figure gives a prior for how much would survive verbalising the soft context.

### 13. Model diffing of base versus chat models
- Julian Minder, Clément Dumas, Caden Juang, Bilal Chugtai et al., "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning", 2025 (NeurIPS 2025). arXiv:2504.02922, https://arxiv.org/abs/2504.02922
- Clément Dumas, Julian Minder, Neel Nanda, "What We Learned Trying to Diff Base and Chat Models (And Why It Matters)", LessWrong, 30 Jun 2025. https://www.lesswrong.com/posts/xmpauEXEerzYcJKNm/what-we-learned-trying-to-diff-base-and-chat-models-and-why (page fetched)
- **What they show:** Using crosscoders and sparse autoencoders trained on base-minus-chat activation differences, they find chat-specific latents (refusal, false information, personal questions). Many apparently chat-only latents turn out to be artifacts of the method.
- **Where they fit:** Discussion (line 343 and the "mech. interp." future work).
- **Why they matter:** They are the activation-level counterpart to the post's likelihood-level question of what post-training adds that the base model lacks. Genuinely chat-only latents would be direct evidence against strong PSM.

### 14. Superficial-alignment debate (cite as a group)
- Chunting Zhou, Pengfei Liu, Puxin Xu, Srini Iyer et al., "LIMA: Less Is More for Alignment", 2023. arXiv:2305.11206, https://arxiv.org/abs/2305.11206. This is the source of the superficial alignment hypothesis.
- Mohit Raghavendra, Vaskar Nath, Sean Hendryx, "Revisiting the Superficial Alignment Hypothesis", 2024. arXiv:2410.03717, https://arxiv.org/abs/2410.03717. Post-training performance follows a power law in the number of examples, which argues against "style only".
- Hao Zhao, Maksym Andriushchenko, Francesco Croce, Nicolas Flammarion, "Is In-Context Learning Sufficient for Instruction Following in LLMs?", 2024. arXiv:2405.19874, https://arxiv.org/abs/2405.19874. URIAL-style in-context alignment still falls short of instruction fine-tuning, especially for stronger base models.
- John Hewitt, Nelson F. Liu, Percy Liang, Christopher D. Manning, "Instruction Following without Instruction Tuning", 2024. arXiv:2409.14254, https://arxiv.org/abs/2409.14254. *(From memory: training on responses only, or even a small hand-written rule-based adjustment, produces instruction following, so the needed change is small.)*
- **Where they fit:** Introduction and Discussion; the style confound (line 443).
- **Why they matter:** "Strong PSM" is close to the superficial alignment hypothesis applied to character. Zhao et al. is a direct analogue of the post's finding that context-based proxies fall short of fine-tuning.

### 15. Fine-tuning reuses existing mechanisms (weak-PSM support)
- Samyak Jain, Robert Kirk, Ekdeep Singh Lubana, Robert P. Dick et al., "Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks", 2023. arXiv:2311.12786, https://arxiv.org/abs/2311.12786. *(From memory: fine-tuning learns a minimal "wrapper" on top of capabilities the model already has.)*
- Nikhil Prakash, Tamar Rott Shaham, Tal Haklay, Yonatan Belinkov et al., "Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking", 2024. arXiv:2402.14811, https://arxiv.org/abs/2402.14811
- Jake Ward, Chuqiao Lin, Constantin Venhoff, Neel Nanda, "Reasoning-Finetuning Repurposes Latent Representations in Base Models", 2025. arXiv:2507.12638, https://arxiv.org/abs/2507.12638
- **Where they fit:** "Strong vs Weak PSM" (lines 37–55), next to the Anthropic quote on "reuse of existing mechanisms".
- **Why they matter:** They are concrete mechanistic evidence for the inductive-bias, reuse-of-mechanisms view that the post calls weak PSM.

### 16. Other logit-mixture prior art
- Alisa Liu, Maarten Sap, Ximing Lu, Swabha Swayamdipta et al., "DExperts", 2021. arXiv:2105.03023, https://arxiv.org/abs/2105.03023
- Jasper Dekoninck, Marc Fischer, Luca Beurer-Kellner, Martin Vechev, "Controlled Text Generation via Language Model Arithmetic", 2023. arXiv:2311.14479, https://arxiv.org/abs/2311.14479
- **Where they fit:** Line 137 ("persona basis components can combine linearly") and line 247 (the fit uses large opposite-sign weights on similar personas).
- **Why they matter:** The post's "HHH +1.70 minus detailed-helpful −1.02" pattern is the expert/anti-expert construction from DExperts. Model arithmetic explicitly composes prompted copies of the same model with signed weights in logit space, which is very close to the geometric persona mixture. Citing them shows the form is established. The post's contribution is fitting the weights to a target model and reading the gap.

### 17. Concurrent persona work on the same model families
- Viktor Moskvoretskii, Dominik Glandorf, Jorge Medina Moreira, Tanja Käser et al., "Tracing Persona Vectors Through LLM Pretraining", 2026. arXiv:2605.13329, https://arxiv.org/abs/2605.13329. Persona vectors form within 0.22% of OLMo-3-7B pretraining and still steer the post-trained Instruct model. That is relevant evidence that the persona basis exists in the same Olmo base model.
- Minwoo Kang, Téa Wright, Seun Eisape, Ayush Raj et al., "Pretrained Persona Mixture Models and Tandem Models for Human Simulation", 2026. arXiv:2609.22607, https://arxiv.org/abs/2609.22607. This paper uses the term "Persona Mixture Models" for base models used as calibrated simulators of humans. **The terminology collides with the post's section title**, so a footnote is worth considering.
- Selen Erkan, Bastian Boll, Kristian Kersting, Björn Deiseroth et al., "Beyond Prompt and Parser Engineering: Soft-Prompt Tuning for Automated LLM Evaluation", 2026. arXiv:2606.12117, https://arxiv.org/abs/2606.12117. Ten soft-prompt vectors close the format gap between base and Instruct on benchmarks, across models that include Olmo-3-7B and Llama-3.1-8B. It is relevant to the MMLU transfer result (line 403) and to the finding that very short soft contexts already capture most of the gain.

---

## Searched but not recommended
- Asvin G, "The Assistant as a Privileged Persona", arXiv:2606.00545 (entropy-gap signatures of the Assistant persona): related, but marginal.
- Du et al., "How Post-Training Reshapes LLMs", arXiv:2504.02904: general mechanistic survey; optional.
- Cleo Nardo, "The Waluigi Effect (mega-post)", LessWrong 2023, https://www.lesswrong.com/posts/D7PumeYTDPfBTp3i7/the-waluigi-effect-mega-post: relevant only to the evil-persona or negative-weight discussion. It could go next to line 247, but the argument is informal.
- Lester et al., "The Power of Scale for Parameter-Efficient Prompt Tuning", arXiv:2104.08691: the standard citation for the soft-context method (line 275). It is worth one link, but it is not a finding.

## Limits of this search
- I ran about eight web searches and read abstracts only. I did not read full papers, so the "(from memory)" details need checking.
- The 2026 search was not exhaustive. There may be concurrent LessWrong or Alignment Forum posts on persona mixtures that the search engine does not index well.
