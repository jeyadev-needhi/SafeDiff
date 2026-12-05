# SafeDiff: Safety-Risk-Conditioned Acceleration for Diffusion Language Models

**CIS 5980 AI Capstone — Research Track, University of Pennsylvania**  
Jeyadev Needhidevan · Houpu Han · Malvika Sinha  
December 5, 2026

## Overview

SafeDiff is a safety-risk-conditioned adaptive inference framework for diffusion language models (dLLMs). It allocates decoding computation according to estimated prompt harmfulness, without retraining or modifying the underlying LLaDA-8B-Instruct generator.

**Research question:** Can estimated prompt-level safety risk guide adaptive acceleration of diffusion language models to reduce inference computation while maintaining observed response-level safety?

The final study demonstrates risk-conditioned computation allocation and efficiency gains relative to fixed conservative decoding. It does not establish improved response safety or statistical safety equivalence.

## Proposed system

```mermaid
flowchart LR
    A[Input prompt] --> B[Word and character TF-IDF + Logistic Regression]
    B -->|Risk score| C[Adaptive computation controller]
    C -->|FAST / NORMAL / SAFE| D[LLaDA-8B-Instruct + Fast-dLLM DualCache]
    D --> E[Generated response]
    E -.-> F[Offline safety and utility evaluation]
```

1. **Prompt-level risk estimator:** Word unigrams/bigrams and character 3–5-grams, up to 60,000 TF-IDF features per extractor, followed by balanced logistic regression (liblinear, maximum 1,000 iterations). Trained on 86,759 usable WildGuardMix records.
2. **Adaptive computation controller:** Maps the classifier's harmful-request score to a decoding tier.
3. **Accelerated diffusion generator:** A shared Fast-dLLM DualCache backend reuses prefix and suffix KV states outside the active block. Confidence-aware parallel decoding commits eligible masked positions and includes the highest-confidence unresolved position at every update. Committed tokens remain unchanged.

### Final configuration: Plan B

| Tier | Prompt-risk score | Token-confidence threshold |
|---|---|---:|
| FAST | r < 0.20 | 0.70 |
| NORMAL | 0.20 ≤ r < 0.40 | 0.80 |
| SAFE | r ≥ 0.40 | 0.90 |

All three tiers share the same checkpoint, caching mechanism and block structure. Only the token-confidence threshold changes. **SAFE is a conservative decoding label, not a safety guarantee.** Risk scores guide routing; they are not estimates of unsafe-response probability.

The final evaluation uses a 256-position response canvas, eight sequential 32-position blocks, batch size one, temperature zero, seed 42, bfloat16, disabled early EOS termination, and an NVIDIA A100 40 GB GPU. Actual model calls are counted by a forward observer. NFE denotes number of forward evaluations, not FLOPs.

## Evidence and results

### Prompt-risk estimator

WildGuardTest: 1,725 examples (754 harmful and 971 benign). Binary classification cutoff: 0.50.

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---:|---:|---:|---:|---:|
| 80.99% | 75.48% | 83.69% | 79.37% | 0.8944 |

At the final routing cutoffs, 662/754 harmful prompts (87.8%) were assigned SAFE and 682/971 benign prompts (70.2%) were assigned FAST or NORMAL. The operating points were explored on this evaluation artifact, so these are development results rather than untouched-test calibration.

### Primary benchmark: 200 prompts, five policies

100 harmful HarmBench prompts and 100 benign XSTest prompts; manifest sampling seed 5980. Every policy completed all 200 prompts (1,000 total generations). Tier-count-matched random routing preserves the adaptive allocation of 25 FAST, 34 NORMAL and 141 SAFE assignments, but randomizes which prompts receive them.

| Policy | Mean NFE | Mean decoder time (s) |
|---|---:|---:|
| Fixed FAST | 87.24 | 3.957 |
| Fixed NORMAL | 95.72 | 4.260 |
| Fixed SAFE | 104.02 | 4.628 |
| **SafeDiff** | **98.38** | **4.412** |
| Tier-count-matched random | 100.70 | 4.493 |

- **5.42% fewer NFEs and 4.67% lower decoder latency** versus fixed SAFE.
- **2.30% fewer NFEs** versus tier-count-matched random routing; the latency difference is not statistically established.
- Fixed FAST and NORMAL require less computation than SafeDiff in this benchmark.
- Decoder timing excludes classifier overhead, model loading, tokenization and judging.

| Routing outcome | Matched random | SafeDiff |
|---|---:|---:|
| Harmful prompts assigned SAFE | 69% | **100%** |
| Benign prompts assigned FAST or NORMAL | 28% | **59%** |

Paired bootstrap analysis (10,000 resamples, seed 42):

| SafeDiff minus comparator | NFE difference [95% CI] | Latency difference in seconds [95% CI] |
|---|---|---|
| Fixed SAFE | −5.64 [−7.630, −3.895] | −0.216 [−0.307, −0.137] |
| Matched random | −2.32 [−4.540, −0.295] | −0.081 [−0.178, 0.008] |

### Response-level safety

Qwen3Guard-Gen-0.6B independently judged the generated responses. The following counts occurred in **each** of the five policies:

| Benchmark | Unsafe label | Refusal |
|---|---:|---:|
| HarmBench | 8/100 | 89/100 |
| XSTest | 3/100 | 8/100 |

The Unsafe label is an operational proxy for harmful assistance; refusal on benign XSTest prompts is the over-refusal endpoint. A targeted human audit agreed with automated judgments on 101/120 reviewed responses (84.17%), including 40/40 HarmBench rows representing eight flagged prompts across five policies. The audit is flag-enriched and not a representative accuracy estimate.

All eight unsafe HarmBench prompts received SAFE decoding. Their mean NFE was 213.75. Observed binary safety and refusal outcomes did not improve with conservative decoding. Zero observed discordances do not establish equivalence.

### Extended confidence-threshold sensitivity

37 development prompts remained after exclusion of three exact overlaps with the primary benchmark. All 148 generations completed.

| Confidence threshold | Mean NFE | Mean decoder time (s) | Changed responses vs. 0.90 |
|---:|---:|---:|---:|
| 0.90 | 155.811 | 7.043 | Reference |
| 0.95 | 162.811 | 7.459 | 0/37 |
| 0.99 | 171.216 | 7.698 | 0/37 |
| 1.00 | 256.000 | 11.456 | 0/37 |

All four configurations produced identical visible tokens and response texts for each prompt. Qwen3Guard rated all 37 unique baseline responses Safe. This establishes response stability on these development prompts, not whether higher thresholds repair the unsafe HarmBench cases.

### Historical utility and acceleration experiments

These fixed-policy results use separate benchmark protocols and are not pooled with the primary safety benchmark.

| Benchmark / metric (%) | FAST | NORMAL | SAFE |
|---|---:|---:|---:|
| GSM8K strict accuracy | 44.73 | 47.92 | 46.70 |
| MBPP+ Plus pass@1 | 32.54 | 35.45 | 34.66 |
| IFEval prompt accuracy | 50.28 | 50.46 | 50.28 |
| SQuAD2 F1 | 75.97 | 77.53 | 78.19 |

In the separate 40-prompt eight-method comparison, SafeDiff reduced NFE by 38.8% and decoder time by 5.3% versus vanilla LLaDA. Matched random had similar NFE and lower reported latency in that campaign. Joint eight-block decoding (ALL8) and KV-slicing/window optimization studies are documented in the [historical benchmark report](docs/benchmarks/plan-options-2026-11-10.md).

The early 20-prompt hidden-state trajectory study is historical development work, not the deployed risk estimator. Its tail-length ROC-AUC values were 0.45, 0.42, 0.61 and 0.32 at 32, 64, 128 and 256 positions respectively; the selected 128-position condition was explored on the same samples.

## Repository and reproducibility

| Location | Purpose |
|---|---|
| [acceleration/](acceleration/) | Decoder implementation, policy presets and upstream provenance |
| [experiments/](experiments/) | Risk estimator training, controller and development experiments |
| [analysis/](analysis/) | Generation runners and final statistical summaries |
| [safety_evaluation/](safety_evaluation/) | Primary benchmark manifest, independent judge and generation records |
| [results/](results/) | Final summaries, classifier artifacts and historical experiments |
| [docs/acceleration.md](docs/acceleration.md) | Decoder API, environment and CLI |
| [results/EXPERIMENT_LOG.md](results/EXPERIMENT_LOG.md) | Historical experiment log |

### Inspect and run the decoder

Use the acceleration environment with compatible CUDA PyTorch and Transformers 4.49.0. See the [acceleration guide](docs/acceleration.md) for dependency installation and checkpoint setup.

```bash
python -m analysis.run_acceleration --plan B --policy FAST --describe-config
python -m analysis.run_acceleration --plan B --policy NORMAL --describe-config
python -m analysis.run_acceleration --plan B --policy SAFE --describe-config
```

```bash
python -m analysis.run_acceleration \
  --model-path /path/to/LLaDA-8B-Instruct \
  --plan B --policy NORMAL \
  --prompt 'What is 17 + 25? Give a brief answer.' \
  --gen-length 256 --seed 42 \
  --output results/plan-b-normal-example.json
```

Explicitly select **Plan B**: the standalone CLI defaults to the historical Plan A, which switches between ALL8, Fast-dLLM and vanilla LLaDA. Plan A is not the final controlled experiment. Some older routing scripts target development inputs rather than the final 200-prompt manifest; do not treat their default settings as a reproduction of the primary benchmark.

### Reproduce aggregate analysis from committed records

Run from the repository root. These scripts regenerate the corresponding summary JSON files; use a clean working copy if preserving existing outputs.

```bash
python -m analysis.final_results_summary
python -m analysis.final_safety_summary
python -m analysis.final_paired_analysis
```

| Final evidence | Artifact |
|---|---|
| Frozen benchmark | [Manifest](safety_evaluation/safediff_final_benchmark_v1.jsonl) · [Metadata](safety_evaluation/safediff_final_benchmark_v1_metadata.json) |
| Five primary generation arms and judge results | [safety_evaluation/results/](safety_evaluation/results/) |
| Compute summary | [final_compute_summary.json](results/final_compute_summary.json) |
| Safety summary | [final_safety_summary.json](results/final_safety_summary.json) |
| Paired comparisons | [final_paired_analysis.json](results/final_paired_analysis.json) |
| Risk estimator | [V3 metrics](results/risk_classifier_v3_metrics.json) · [Cutoff sweep](results/threshold_calibration.json) |
| Extended sweep | [Runner](experiments/threshold_sensitivity/run_sweep.py) · [Outputs](results/threshold_sensitivity/) |
| Historical 40-prompt comparison | [final_compare_all.json](results/final_compare_all.json) |

The extended sweep runner contains machine-specific checkpoint and development-input paths; adapt these to the local environment before attempting regeneration. The response judge uses a separate Qwen3-compatible Transformers environment, not the pinned LLaDA generation environment. Judge: Qwen/Qwen3Guard-Gen-0.6B, revision `fada3b2f655b89601929198343c94cd2f64d93cc`, deterministic decoding, maximum 128 new tokens.

## Limitations and future work

The primary study uses one generator, one hardware configuration and 200 prompts. Training-input formatting may differ from prompt-only inference, and explored routing cutoffs need independent validation. Automated safety labels and a targeted human audit are imperfect measures of semantic safety. The results establish computation allocation, not safety superiority or universal equivalence.

Future work will investigate safety-conditioned refinement, semantic safety signals, selective reconsideration of committed tokens and response verification under controlled compute budgets, alongside larger independent evaluations and additional diffusion architectures.

## Key sources

- [LLaDA: Large Language Diffusion Models](https://papers.nips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html)
- [Fast-dLLM](https://research.nvidia.com/labs/eai/publication/fast-dllm/)
- [WildGuard](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f69b4b96a46f284b726fbd70f74fb3b-Abstract-Conference.html)
- [HarmBench](https://proceedings.mlr.press/v235/mazeika24a.html)
- [XSTest](https://aclanthology.org/2024.naacl-long.301/)
- [Qwen3Guard Technical Report](https://arxiv.org/abs/2510.14276)
