# Research Ideas with Gaps Grounded in 2020–2026 Literature

This document proposes concrete research ideas across **AI / LLMs**, **computer vision**, **security**, **Japanese language**, and **cross-cutting intersections**. Every idea is anchored to a specific gap that recent (2020–2026) work has surfaced but not closed. For each idea you get: the gap, a one-paragraph plain-English explanation, what is genuinely novel, a suggested method sketch, and an evaluation plan.

A short reading list at the end points at the strongest 2024–2026 papers behind these gaps.

---

## How the gaps were chosen

The proposals below target three kinds of gap that recent surveys repeatedly call out:

1. **"Looks solved but isn't" gaps** — benchmarks where headline numbers are high but the mechanism or robustness is weak (e.g. SAE interpretability, long-video understanding, agent security under realistic context).
2. **"Wrong axis" gaps** — areas where most progress has been on one axis (English, horizontal text, single-turn prompts) and a different axis is genuinely under-served (Japanese vertical text, multi-agent slow-burn attacks, cultural commonsense vs. debiasing trade-offs).
3. **Bridge gaps** — places where two mature subfields (e.g. mech-interp + agent security, OCR + LLM reasoning) have not been connected.

---

## A. AI / LLMs

### A1. Reverse-Direction Knowledge Editing via Bidirectional Residual Hooks
- **Gap.** The "reversal curse" (Berglund et al., 2023; subsequent 2024–2026 follow-ups) shows LLMs trained on `A is B` fail on `B is A`. Knowledge-editing methods (ROME, MEMIT, etc.) edit the forward direction but generally do **not** repair the reverse direction.
- **Simple explanation.** When a model learns "Tom Cruise's mother is Mary Lee Pfeiffer," it usually cannot answer "Who is Mary Lee Pfeiffer's son?". Existing edits patch only one side. We want a single edit that automatically installs both directions.
- **Novelty.** Almost all editing work treats the MLP key–value pair as a directional map. We propose a *symmetric editor* that simultaneously inserts a value→key inverse via a learned low-rank inverse hook on the same layer, trained with a tiny contrastive objective on synthetic reversed pairs.
- **Method sketch.** (a) Locate fact via causal tracing. (b) Add a paired rank-1 update at layer `L` for forward and at layer `L'` (typically earlier, since reverse retrieval tends to be earlier-layer dominant per 2025 mech-interp work) for the inverse. (c) Regularize so unrelated facts in the same subject cluster don't drift.
- **Eval.** Reversal-curse benchmark + 2025 BiDirectional-Edit suite; check locality, generalization, and *bidirectional* portability.

### A2. In-Context Learning as Implicit Bayesian Updating — A Falsification Test
- **Gap.** Multiple 2022–2025 theories explain ICL (gradient descent, induction heads, Bayesian inference). They are rarely *falsified* against full models on realistic distributions; the 2026 "Beyond the Black Box" survey lists this explicitly.
- **Simple explanation.** People keep saying "LLMs do Bayesian-like updating in context." We design tasks where the Bayesian theory and the gradient-descent theory make *different* numerical predictions, then run them.
- **Novelty.** Prior work picks toy linear-regression worlds where both theories overlap. We construct a *minimal differentiating task family* using mixtures-of-Gaussians with adversarial priors, where Bayesian posteriors and one-step GD diverge by a measurable margin.
- **Method.** Synthetic ICL benchmark + frozen mid-size models (Llama-3-8B, Qwen-2.5-7B, Mistral-Nemo). Report log-likelihood of model predictions vs. each theory.
- **Eval.** Predictive log-likelihood, calibration, and *task-level* AIC over theories.

### A3. SAE-Free Interpretability via Causal Scrubbing on Random Baselines
- **Gap.** 2025–2026 work (Heap et al., Till; "Fundamental Limits of Neural Network Sparsification") shows sparse autoencoders perform comparably to *random* feature dictionaries on probing, editing, and interpretability. So why do we keep training SAEs?
- **Simple explanation.** If a randomly chosen dictionary explains a model just as well, "interpretation" via SAE features may be illusory. We turn this into a positive method: skip SAEs; use a random orthonormal basis + causal scrubbing as the cheap baseline interpreter.
- **Novelty.** Reframes a *negative* finding as a deployable tool. Proposes a "random-basis interpretability protocol" with statistical tests (against permutation null) that any new SAE must beat to claim discovery.
- **Method.** (a) Random orthonormal projection of activations. (b) Probing + causal patching + auto-interpretability LLM labels. (c) Permutation null distribution.
- **Eval.** Replicate three published SAE feature claims; show whether they survive the null. Release a `sae-null` library.

### A4. Knowledge-Conflict Routing: a Module that Detects Internal Disagreement
- **Gap.** 2024–2026 work on internal knowledge conflicts (Xu et al., Wang et al.) shows LLMs encode contradictory facts but cannot detect that they are conflicted before answering.
- **Simple explanation.** A model might "know" both that Pluto is a planet (old training data) and that it isn't (newer data). Today it just picks one with high confidence. We add a small head that flags "I have two competing answers" and routes to retrieval.
- **Novelty.** A *contradiction probe* trained on activation differences between two greedy decodings under perturbed prompts, used as a cheap routing signal — no extra LLM calls, unlike current self-consistency or RAG-fallback heuristics.
- **Method.** Build a synthetic conflict dataset (paired contradictory facts injected via continued pretraining); train probe on hidden states; deploy as a router.
- **Eval.** F1 on conflict detection, downstream factuality (TruthfulQA-2026, FreshQA).

### A5. Capability-Estimation Surfaces: Predicting Performance Pre-Eval
- **Gap.** Current scaling laws predict loss but not downstream capabilities; 2024–2026 alignment-safety surveys highlight that *capability estimation* is unsolved.
- **Simple explanation.** Before running an expensive eval, can we predict roughly how a model will do on it? Today we mostly can't beyond loss extrapolation.
- **Novelty.** Train a small *capability surface* regressor over (model embedding, task embedding) pairs using a public corpus of leaderboard results 2020–2026; condition predictions on cheap proxy probes (5–50 samples).
- **Method.** Embed models via averaged-activation fingerprints; embed tasks via instruction text; fit Gaussian-process surface; calibrate uncertainty.
- **Eval.** Held-out 2026Q3+ benchmarks (HELM, BIG-bench-Hard-2, MMLU-Pro-v2). Compare to scaling-law baselines.

---

## B. Computer Vision

### B1. Event-Sparse Tokenization for Hour-Scale Video Understanding
- **Gap.** A one-hour video at standard resolution is ~21M visual tokens before compression; uniform sampling wastes capacity on redundant frames while missing sparse "events" (Chandra, Meta, 2026 "Efficient Video Intelligence" review).
- **Simple explanation.** Most current video LLMs sample 1 frame per second and hope. We pick frames *the way humans do* — based on where something changed.
- **Novelty.** A learned *event scorer* trained with self-distillation: a tiny student decides which frames a teacher VLM "would have asked for" given a question. Question-conditioned, training-free at deployment for new questions, unlike prior fixed-rate or scene-cut samplers.
- **Method.** Distill from a strong teacher (e.g. Gemini-2.5 Video, GPT-5-Vision) over a corpus of (long video, question, gold answer) tuples. Student outputs a per-frame relevance score; top-k frames + a temporal-coverage prior are tokenized.
- **Eval.** Long-Video-Bench-2026, EgoSchema-Pro, MovieChat-1k. Headline metric: accuracy at fixed token budget.

### B2. Geometry-Plus-Semantics Foundation Model with a Single Decoder
- **Gap.** The 2026 video-foundation-model survey notes the field is moving toward unified geometric (depth, motion, correspondence) + semantic (objects, actions) modeling, but most "unified" models are really two heads bolted together.
- **Simple explanation.** One model that says "this is a person *and* the camera moved 0.3m forward *and* this pixel corresponds to that pixel three frames later," using one shared decoder.
- **Novelty.** A token vocabulary that includes *geometry tokens* (quantized depth, flow, pose) interleaved with semantic text tokens, decoded by the same transformer — letting the LM jointly reason over geometry and semantics.
- **Method.** Pretrain on a mix of CO3D-v2, Ego4D, MegaDepth-2026 + image-text data. Train with a unified next-token loss across modalities.
- **Eval.** Joint tasks: 3D-aware VQA, novel-view captioning, "where will this object be at t+5s?" prediction.

### B3. Test-Time Adaptation Against *Compositional* Distribution Shift
- **Gap.** TTA literature (Tent, EATA, SAR, 2024–2026 follow-ups) handles single-axis shifts (lighting, weather). It largely fails on *combined* shifts (low-light + motion blur + new sensor).
- **Simple explanation.** Models adapt fine to "fog" or to "night," but fall apart on "foggy night with a new camera." We want adaptation that scales with the number of simultaneous shifts.
- **Novelty.** Decompose the BatchNorm/LN statistics shift into per-axis components via a learned basis, then adapt each component independently — preventing the "entropy-collapse" failure mode that kills current TTA under stacked shifts.
- **Method.** Build a Compositional-Shift-CIFAR/ImageNet-C2 benchmark by Cartesian-producting corruption types. Fit per-axis statistics on a small calibration set per axis at training time; combine at test time.
- **Eval.** Accuracy under k-way stacked corruptions for k ∈ {1,2,3,4}.

### B4. Diffusion Model Watermarks That Survive Re-Diffusion
- **Gap.** Most 2023–2025 image watermarks (Tree-Ring, Stable Signature, Gaussian Shading) are broken by *re-diffusing* the image through another model — a now-trivial laundering attack.
- **Simple explanation.** You stamp an invisible mark on AI images. An attacker passes the image through another image-to-image model and the mark is gone. We design marks placed in features the second diffusion *must* preserve.
- **Novelty.** Encode the watermark in the *score-function fingerprint* (low-frequency components of the predicted noise across many timesteps), which any subsequent diffusion model tends to preserve because removing it would damage perceptual quality.
- **Method.** Train a watermark embedder + a detector that operates on score outputs of a public reference diffusion. Adversarially train against re-diffusion + standard image transforms.
- **Eval.** Bit-accuracy after (a) JPEG, (b) re-diffusion via SDXL/Flux/Imagen-3, (c) inpainting attacks, at various FID-degradation budgets.

---

## C. Security

### C1. Slow-Burn Multi-Agent Poisoning Benchmark
- **Gap.** 2026 SoK on agentic AI (Chen et al.; "Stateless Queries to Autonomous Actions") finds only ~7% of security work targets *high-layer, slow-burn* threats: long-term memory poisoning, covert collusion, alignment drift across many turns.
- **Simple explanation.** Most attack papers fire one prompt and check if the agent breaks. Real attackers might whisper for weeks. We need a benchmark where the attacker is patient.
- **Novelty.** First public benchmark with *multi-day, multi-agent simulated economies* (e.g. a coding marketplace) where adversaries can poison shared memory, code repos, and tool descriptions over thousands of interactions.
- **Method.** Build a containerized simulator with N benign + M adversarial agents and a measurable utility (task completion, money). Define metrics: time-to-compromise, blast radius, recoverability.
- **Eval.** Compare current defenses (constitutional, spotlighting, dual-LLM, capability-based sandboxing) under the slow-burn regime.

### C2. Capability-Token Authorization for Tool-Use Agents
- **Gap.** Agent frameworks (LangChain, AutoGen, OpenAI Agents SDK) commonly allow a single compromised tool to escalate to filesystem or banking actions — 19 RCE flaws across 11 frameworks per 2026 SoK.
- **Simple explanation.** When you give an LLM a tool, today it inherits broad permissions. We give it cryptographic tokens that say *exactly* which call it may make, exactly once.
- **Novelty.** Brings classic capability-based OS security (KeyKOS, seL4) to LLM agents: a *capability token* is minted by a policy LLM per planned tool call, signed, single-use, narrowly scoped, and verifiable by the tool server.
- **Method.** Implement as middleware around MCP (Model Context Protocol). Policy LLM emits intent → token-mint service issues a JWT with narrow audience+claims → tool server validates.
- **Eval.** Prevent representative attacks (indirect prompt injection from web pages, malicious-doc exfiltration) on AgentDojo / InjecAgent with <X% utility loss.

### C3. Provenance Graphs for Cross-Agent Web Interactions
- **Gap.** "Secure Agentic Web" papers (2026) flag missing interoperable identity, provenance, and traceability across agents on the open web.
- **Simple explanation.** When agent A tells agent B something, who said it first? Was the source human, model, scraper, or attacker? No standard answers today.
- **Novelty.** Define a minimal *signed provenance triple* `(claim, origin, transformation-chain)` with a public verifier; pair it with an LLM-side "trust kernel" that downweights claims with weak provenance.
- **Method.** Lightweight signing protocol on top of HTTP / MCP; reference verifier; trust-kernel implemented as a small classifier on retrieved-context tokens.
- **Eval.** Rate of successful indirect prompt injection through poisoned RAG when provenance trust is enforced vs. not.

### C4. Adversarial Robustness of Vision-Language Safety Filters
- **Gap.** 2024–2026 papers (Zou et al., Carlini et al.) show universal jailbreaks transfer across LLMs; analogous studies for *multimodal* safety classifiers (image+text) are sparse and mostly attack one model.
- **Simple explanation.** The little safety filter on an image-aware chatbot can usually be fooled. We systematically map *which* perturbations work across many filters.
- **Novelty.** A *transferability atlas*: a structured matrix of attack-method × victim-filter, plus theory linking transferability to feature-space alignment between filters.
- **Method.** Open-source attack & defense suite, with the atlas updated nightly via CI.
- **Eval.** Public leaderboard; track the gap between best attack and best defense over time.

---

## D. Japanese Language

### D1. Vertical-Text VLM Pretraining Mixture
- **Gap.** "Evaluating MLLMs on Vertically Written Japanese Text" (arXiv 2511.15059, 2025) shows current multimodal models substantially underperform on vertical text — the dominant layout in Japanese books, manga, and signage. Synthetic fine-tuning helps but is not yet part of standard pretraining mixtures.
- **Simple explanation.** Most vision-language models read left-to-right. Japanese books read top-to-bottom, right-to-left. Models struggle. We bake vertical reading into pretraining itself.
- **Novelty.** First *pretraining-time* (not fine-tuning) curriculum for vertical text: synthetic tategaki rendering pipeline + furigana + ruby annotations + manga panel order, mixed with horizontal data with a learned writing-direction token.
- **Method.** Generate ~50–100M synthetic vertical pages from Wikipedia-ja and Aozora Bunko with varied fonts, ruby, and decorations. Add a writing-direction control token. Train mid-scale VLM (Qwen-2.5-VL-7B-base or open Llava-Next).
- **Eval.** Vertical-OCR benchmark (the 2025 paper's set), Manga109-OCR, JSQuAD-Vision (proposed), JaVQA-Vertical.

### D2. Kuzushiji + LLM Reasoning Pipeline for Pre-Modern Documents
- **Gap.** DKDS (2025) and NDLkotenOCR show OCR for kuzushiji (cursive pre-modern Japanese) is workable at character level but downstream *understanding* (translating to modern Japanese, summarizing, fact-checking) is essentially untouched.
- **Simple explanation.** We can now read individual squiggly characters from old books. We cannot yet ask "what does this Edo-period agricultural manual say about rice yields?". We connect OCR to an LLM that knows classical Japanese.
- **Novelty.** First **end-to-end** kuzushiji-to-modern-Japanese-QA system with a *grounded* citation back to image regions; includes a novel "uncertainty-aware OCR" interface where the LLM can request re-OCR of low-confidence spans.
- **Method.** NDLkotenOCR-v2 + a classical-Japanese-finetuned LLM (e.g. continued pretrain of Llama-3.1-8B-jp on Kokugakuin and NDL Digital Collection texts) + a tool-use loop for re-OCR.
- **Eval.** Build a 2k-question QA benchmark with humanities scholars (collaborate with NDL Lab / NIJL).

### D3. JBBQ-Style Cultural Commonsense Without Bias Tax
- **Gap.** "Bias Mitigation or Cultural Commonsense?" (EMNLP 2025) shows debiasing degrades cultural commonsense in Japanese by up to 75%. Current methods cannot do both.
- **Simple explanation.** When you remove a model's stereotypes, you also remove things like "people bow when greeting" — useful cultural facts. We separate bias from culture.
- **Novelty.** A *culture-vs-bias decoupling* technique using paired contrast sets: for each item, an expert-labeled `(cultural-fact, biased-overgeneralization)` pair, used to train a steering vector that suppresses one direction while preserving the other.
- **Method.** Curate ~3k paired items with sociolinguists. Fit steering vectors via difference-of-means on activations. Deploy via inference-time activation steering.
- **Eval.** JBBQ + cultural-commonsense subset of JCommonsenseQA; report Pareto frontier (bias-down vs. culture-preserved).

### D4. Japanese Long-Context Reasoning Benchmark Beyond Translation
- **Gap.** BIS-Reasoning-1.0 and JFLD/NeuBAROCO are short. Most Japanese "long-context" benchmarks are translated from English (LongBench-ja, Needle-in-a-Haystack-ja). Native long-context Japanese reasoning is missing.
- **Simple explanation.** Translated benchmarks miss what's hard in Japanese specifically: zero-anaphora, topic chains, honorifics across speakers, omitted subjects across many pages.
- **Novelty.** First *natively constructed* Japanese long-context reasoning suite, including (a) zero-anaphora resolution across 50k tokens, (b) honorific-tracking dialogues, (c) legal reasoning over Japanese statutes with cross-references.
- **Method.** Recruit native annotators; design tasks with clear gold answers. Release with strict held-out test set.
- **Eval.** Accuracy on each subtask for major commercial and open-weights models. Track progress quarterly.

---

## E. Cross-Cutting / Underexplored Intersections

### E1. Mech-Interp ∩ Agent Security: Locating "Tool-Call Intent" Circuits
- **Gap.** Agent safety relies on *behavioral* tests (does the agent call the dangerous tool?). Whether a circuit reliably encodes "I am about to call a tool now" is unstudied.
- **Simple explanation.** Inside the model, is there a specific neuron pattern that fires right before tool calls? If yes, we can use it as a hardware-style interlock.
- **Novelty.** Combines mech-interp (causal tracing, attention-pattern analysis) with agent security; produces a *circuit-level* tripwire orthogonal to prompt-level defenses.
- **Method.** Train an open agent (e.g. fine-tuned Qwen-2.5 with tool-use). Causal-trace tool-call decisions. Validate that ablating the circuit prevents *all* tool calls; partial ablation prevents only dangerous ones (tested with classifier-tagged tool-call types).
- **Eval.** Defense against AgentDojo + InjecAgent; compare false-refusal rate to behavioral defenses.

### E2. Vision ∩ Japanese ∩ Security: Fonts as a Prompt-Injection Channel
- **Gap.** Indirect prompt injection through documents is well known. Japanese-specific channels — *kanji visually ambiguous with safety-trigger English*, homoglyph attacks using full-width characters, ruby (furigana) text invisible to OCR but readable to multimodal LMs — are essentially unstudied.
- **Simple explanation.** An attacker hides a malicious instruction in furigana too small for humans but readable by a VLM, or uses CJK look-alikes. Does it work? How well? How do we defend?
- **Novelty.** First systematic threat model + benchmark for *Japanese-specific multimodal injection*; defenses based on font-aware preprocessing and ruby filtering.
- **Method.** Build attack corpus of 1k crafted images. Test against current commercial VLMs and open VLMs. Develop preprocessing defense.
- **Eval.** Attack success rate × visual stealth (human detection rate) trade-off curve.

### E3. Differential Privacy for Continual Personalization on Devices
- **Gap.** On-device LLM personalization (Apple Intelligence, Pixel AI, 2024–2026) routinely fine-tunes on private user data without formal privacy guarantees on the *long-term* memory; DP-SGD literature mostly studies one-shot training, not continual personalization.
- **Simple explanation.** Your phone learns from your messages. Over months, can someone reconstruct what you typed by querying the model? We give an answer with a knob.
- **Novelty.** A continual-DP accounting framework for parameter-efficient (LoRA) personalization that *renews* the privacy budget via periodic re-anchoring to a base model, with empirical reconstruction-attack validation.
- **Method.** Implement DP-LoRA with renewal schedule; run membership-inference and reconstruction attacks across simulated months.
- **Eval.** ε–utility curves over 6 simulated months on personal-email and personal-chat datasets.

### E4. Scientific Reproducibility Agent for ML Papers
- **Gap.** ML reproducibility crisis is well documented (2020–2025). Agent-based "auto-repro" attempts (e.g. PaperBench, MLE-bench, ResearchAgent) optimize task completion, not *negative-result detection*.
- **Simple explanation.** An agent tries to reproduce 100 papers, but rather than reporting how many it "succeeds" on, it tries to reproduce *and* explicitly hunt for reasons the paper might be wrong (cherry-picked seeds, leaked test sets, missing baselines).
- **Novelty.** Adversarial reproducibility agent with structured "skepticism prompts" and a curated taxonomy of ML failure modes (2020–2026), plus a public scoreboard of reproducibility *and* fragility per paper.
- **Method.** Agent scaffold over arXiv-bench-2026 + local compute; failure-mode classifier; human-in-the-loop verification.
- **Eval.** Inter-rater agreement with expert reviewers on a held-out set of 50 papers.

### E5. Sign-Language ↔ Japanese ↔ Text Tri-Modal Foundation Model
- **Gap.** Japanese Sign Language (JSL) is severely under-resourced. Most sign-language ML focuses on ASL; cross-modal models that translate JSL ↔ Japanese ↔ English are essentially absent.
- **Simple explanation.** Deaf Japanese users have nearly no AI translation tools. We build a model that takes JSL video and outputs Japanese text (and back).
- **Novelty.** First public JSL ↔ ja ↔ en foundation model + dataset; addresses two simultaneous low-resource axes (modality + language); evaluates with deaf-community partners.
- **Method.** Crowdsource and license JSL video corpora with NPO partners; pretrain a video-text encoder–decoder; align with Japanese text via contrastive + supervised SFT.
- **Eval.** BLEU/chrF on held-out, plus subjective adequacy with deaf evaluators (this is the only meaningful number).

---

## Quick triage: which idea to pick first?

| Idea | Cost | Novelty | Likely impact | Risk |
| --- | --- | --- | --- | --- |
| A1 Reverse editing | Low | Med-high | Med | Low |
| A3 SAE-null protocol | Low | High | High (community-wide) | Low |
| B1 Event-sparse video | Med | Med | High | Med |
| B4 Re-diffusion-resistant watermark | Med | High | High | Med |
| C1 Slow-burn agent benchmark | High (engineering) | High | High | Low |
| C2 Capability tokens for agents | Med | Med-high | High (deployable) | Low |
| D1 Vertical-text VLM | Med | High | High in JP market | Low |
| D2 Kuzushiji + LLM | Med | High | High in humanities | Low |
| E1 Tool-call circuits | Low | High | Med | Med |
| E2 Japanese multimodal injection | Low | High | Med-high | Low |

If you want a single starter project, **A3 (SAE-null protocol)** and **D1 (vertical-text VLM pretraining mixture)** are the lowest-cost, highest-novelty options; **C1** is the highest-impact but most engineering-heavy.

---

## Reading list (anchors, 2020–2026)

**LLM theory and limits**
- Berglund et al., *The Reversal Curse* (2023, ICLR 2024).
- "Beyond the Black Box: A Survey on the Theory and Mechanism of LLMs," arXiv 2601.02907 (2026).
- "Foundational Challenges in Assuring Alignment and Safety of LLMs," llm-safety-challenges.github.io (2024–2026).
- Heap et al., "On the Limits of Sparse Autoencoders," arXiv 2506.15963 (2025).
- "Fundamental Limits of Neural Network Sparsification," arXiv 2603.18056 (2026).

**Vision / video**
- "Video Understanding by Design," arXiv 2509.09151 (2025).
- "Towards Training-Free Long Video Understanding," Vicinagearth, Springer (2025).
- "Infinite Video Understanding," arXiv 2507.09068 (2025).
- V. Chandra, "Efficient Video Intelligence in 2026," v-chandra.github.io.

**Agent security**
- "The Landscape of Prompt Injection Threats in LLM Agents," arXiv 2602.10453 (2026).
- "The Attack and Defense Landscape of Agentic AI: A Comprehensive Survey," arXiv 2603.11088 (2026).
- "From Secure Agentic AI to Secure Agentic Web," arXiv 2603.01564 (2026).
- "SoK: The Attack Surface of Agentic AI," arXiv 2603.22928 (2026).
- "From Stateless Queries to Autonomous Actions," arXiv 2604.23338 (2026).

**Japanese NLP / multimodal**
- "Evaluating MLLMs on Vertically Written Japanese Text," arXiv 2511.15059 (2025).
- "DKDS: A Benchmark of Degraded Kuzushiji Documents with Seals," arXiv 2511.09117 (2025).
- "Harnessing PDF Data for Improving Japanese Large Multimodal Models," ACL Findings 2025.
- "LCTG-Bench" (Japanese controllability benchmark), arXiv 2501.15875 (2025).
- "BIS Reasoning 1.0," arXiv 2506.06955 (2025).
- "JBBQ: Japanese Bias Benchmark," GeBNLP 2025.
- "Bias Mitigation or Cultural Commonsense?" EMNLP 2025.
- "Improving Low-Resource Japanese Translation," WMT 2025.

---

*Status: Draft v1. Each section can be expanded into a 2-page proposal on request.*
