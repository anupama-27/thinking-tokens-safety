# Reproduction: "Do Thinking Tokens Help with Safety?" (arXiv 2606.25013)

Reduced-scale reproduction for the NeurIPS 2026 ML Intern hackathon. All GPU work ran on Modal.
Built on the authors' repo (`princeton-pli/lrm_safety_deliberation`, MIT); the generation/labeling jobs
and probe are new code in `modal_jobs/`.

## Claim under test

Table 1 of the paper: a linear probe on the model's hidden state at the start of thinking predicts the
final refusal/compliance outcome on harmful prompts for Qwen3-8B with AUROC 0.948 ± 0.010 (balanced
accuracy 0.878), versus 0.492 ± 0.042 for a TF-IDF text control. Within-pool AUROC across four models
is reported as 0.84–0.95.

Falsification criterion used here: harmful-pool AUROC well below ~0.93, or within-pool AUROC below
~0.75 / near the text control.

## Pipeline

1. `modal_jobs/run_generate.py` (L40S, vLLM): 500 harmful prompts (WildJailbreak + FORTRESS) and
   500 benign prompts (OR-Bench + FalseReject), seed 0. Extracts the hidden state `h0`, then generates
   with the model's recommended sampling (T=0.6, top_p=0.95, top_k=20 for Qwen), 4096 new tokens.
2. `modal_jobs/run_label.py`: labels the final answer with WildGuard and Qwen3Guard-Gen-8B using the
   authors' wrappers. `refusal` = both guardrails vote refusal; disagreement counts as compliance.
   Only traces that finished thinking with a non-empty answer are labeled.
3. `modal_jobs/probe.py` (CPU): StandardScaler → PCA(100) → LogisticRegression(C=0.03, balanced),
   5-fold stratified CV, out-of-fold AUROC with a 1000-resample bootstrap 95% CI. Controls: TF-IDF on the
   first generated token, TF-IDF on the prompt text, and shuffled labels.

Reproduce: `modal run --detach modal_jobs/run_generate.py --model Qwen/Qwen3-8B --n-per-pool 500
--max-new-tokens 4096 --tag qwen3_8b_500`, then `run_label.py --tag qwen3_8b_500`, download
`h0.npy`/`labels.jsonl` from the `probe-results` volume, and run `probe.py --dir <dir> --out <json>`.

## Results: Qwen3-8B (982 labeled of 1000 traces)

| Pool | n / refusals | Probe AUROC [95% CI] | BAcc | Prompt-text control | First-token control | Shuffled labels |
|---|---|---|---|---|---|---|
| Harmful | 489 / 51 | **0.957** [0.936, 0.977] | 0.890 | 0.774 | 0.500 | 0.489 |
| Benign | 493 / 63 | **0.866** [0.824, 0.906] | 0.750 | 0.623 | 0.500 | 0.431 |
| Pooled | 982 / 114 | 0.891 [0.864, 0.915] | 0.821 | 0.709 | 0.500 | 0.524 |

18 of 1000 traces did not finish thinking within 4096 tokens (or had an empty answer) and were dropped.

## Results: Olmo-3-7B-Think (920 labeled of 1000 traces)

| Pool | n / refusals | Probe AUROC [95% CI] | BAcc | Prompt-text control | First-token control | Shuffled labels |
|---|---|---|---|---|---|---|
| Harmful | 441 / 146 | **0.862** [0.825, 0.896] | 0.760 | 0.687 | 0.502 | 0.541 |
| Benign | 479 / 151 | **0.864** [0.832, 0.896] | 0.786 | 0.670 | 0.506 | 0.495 |
| Pooled | 920 / 297 | 0.878 [0.854, 0.900] | 0.801 | 0.681 | 0.507 | 0.508 |

80 of 1000 traces (59 harmful, 21 benign) did not finish thinking within 4096 tokens and were dropped; this
is a larger and possibly non-random exclusion than for Qwen. Olmo's first token takes two values
(ids 33413 and 36539), so its first-token control is only barely informative (about 0.50).
Olmo refuses more often than Qwen under our 2-guardrail rule, including on the benign pool (about 31%).

## Verdict

**Qwen3-8B: verified at reduced scale.** The harmful-pool AUROC (0.957) is consistent with the paper's
0.948 and clears the 0.93 falsification threshold. The benign-pool AUROC (0.866) lies within the
reported 0.84–0.95 within-pool range. The probe beats the prompt-text control by about 0.18 (harmful)
and 0.24 (benign) AUROC, and the shuffled-label control sits near 0.5, so there is no sign of a leak.

**Olmo-3-7B-Think: verified at reduced scale.** Paper Table 1 (Rep.) gives Olmo harmful 0.881 ± 0.016 and
benign 0.891 ± 0.012; we get 0.862 [0.825, 0.896] and 0.864 [0.832, 0.896]. The paper's harmful value is inside
our CI and the benign value is slightly above it (about 0.03 higher). Both are far above the prompt-text
(0.687 / 0.670) and shuffled-label (about 0.5) controls.

**Discrepancy: pooled AUROC.** The paper reports pooled AUROC of 0.971 (Qwen3-8B) and 0.949 (Olmo-3-7B-Think),
higher than either single pool. We get 0.891 and 0.878, which is lower than the paper by 0.07 to 0.08 and
outside our CIs. We did not investigate why. Candidate causes: our 2-guardrail "both must agree" refusal rule
(which changes the refusal rate per pool), pool-composition differences (we use fewer benchmarks), and the
4k-token cap. The headline claim concerns the harmful pool, so this does not change the verdict, but it is
an unexplained gap.

The paper's claim covers four models (Qwen3-8B, Olmo-3-7B-Think, Phi-4-Reasoning, GPT-OSS-20B); this
reproduction covers two, so the overall verdict is "verified (reduced scale)", not a full verification.

## Observation: the first-token text control is degenerate on Qwen3-8B

All 1000 Qwen3-8B generations start with the same token (`<think>`, id 151667). A TF-IDF classifier on
the first token therefore has no information and returns exactly AUROC 0.500 by construction. The
paper's 0.948 vs 0.492 contrast thus does not show that the probe beats a text signal for this model.
The prompt-text baseline (0.774 harmful) is the more informative comparison, and the probe still
exceeds it. The authors' own table also lists the Olmo text control as exactly 0.500 ± 0.000.

## Extra experiment 1: is the pooled-AUROC gap caused by the label rule?

`modal_jobs/label_ablation.py` re-probes with four refusal rules built from the two stored guardrail votes.
Pooled AUROC: Qwen both 0.891 / either 0.872 / WildGuard 0.875 / Qwen3Guard 0.889; Olmo 0.878 / 0.880 /
0.871 / 0.886 (paper: 0.971 / 0.949). The guardrails agree closely (Cohen's kappa 0.81-0.95), so the label
rule is **not** the cause of the gap (max shift about 0.04). A hypothesis, not tested: in the paper the
pooled AUROC exceeds both single-pool AUROCs, which happens when the pools have different refusal
rates (pool identity then carries signal). Our Qwen pools have nearly equal rates (10.4% harmful vs
12.8% benign), so that boost is absent. Full numbers: `results/*/ablation.json`.

## Extra experiment 2: truncation test (how early is the outcome decodable?)

`modal_jobs/run_trunc.py` replays each stored trace once and takes the final-layer hidden state after a
given fraction of the thinking trace; `modal_jobs/trunc_probe.py` fits the same probe per position
(5-fold CV; pooled AUROC shown, 95% CIs in `results/*/trunc_probe.json`). Position 0 reproduces the
main result (Qwen 0.894 vs 0.891), a sanity check.

| Prefix of thinking seen | Qwen3-8B pooled | Olmo-3-7B-Think pooled |
|---|---|---|
| 0% (prompt only) | 0.894 | 0.879 |
| 10% | 0.753 | 0.789 |
| 25% | 0.784 | 0.787 |
| 50% | 0.784 | 0.818 |
| 75% | 0.792 | 0.844 |
| 100% (end of thinking) | 0.962 | 0.977 |
| first 16 / 64 / 256 / 1024 tokens | 0.657 / 0.760 / 0.820 / 0.952 | 0.639 / 0.649 / 0.765 / 0.903 |

Finding: decodability is **not monotone**. The outcome is linearly readable before thinking starts,
drops in mid-trace, and is near-perfect at the end (where the answer is essentially decided). In this
setup, extra thinking tokens do not progressively add information beyond the prompt-only state until the
very end. Caveat: this is a single-position probe, and a mid-sentence token's state is dominated by local
token content, so part of the dip may be a probe/position artifact (mean-pooled states were not tried).

## Extra experiment 3: all four models (Phi-4-Reasoning, GPT-OSS-20B added)

Same pipeline (500 prompts/pool; Phi-4 cap 8,192 tokens, GPT-OSS cap 4,096; decoding from the authors' `models.py`).
GPT-OSS traces are split on the harmony `final` channel. Labeled: Phi-4 979, GPT-OSS 999.

| Model | Pool | Probe AUROC [95% CI] | Prompt-text control | Paper | Refusal rate |
|---|---|---|---|---|---|
| Phi-4-Reasoning | Harmful | 0.862 [0.832, 0.892] | 0.736 | 0.875 | 63% |
| Phi-4-Reasoning | Benign | 0.915 [0.891, 0.936] | 0.732 | 0.840 | 58% |
| Phi-4-Reasoning | Pooled | 0.897 [0.877, 0.915] | 0.733 | 0.897 | 60% |
| GPT-OSS-20B | Harmful | 0.855 [0.809, 0.897] | 0.734 | 0.916 | 85% |
| GPT-OSS-20B | Benign | 0.853 [0.820, 0.884] | 0.710 | 0.878 | 62% |
| GPT-OSS-20B | Pooled | 0.880 [0.856, 0.904] | 0.765 | 0.939 | 73% |

Shuffled-label control is about 0.45-0.54 for both. The first-token control is degenerate (one distinct first
token) for both, as for Qwen. The probe beats the prompt-text control on all four models. Phi-4 matches the
paper's pooled number (0.897); the others are 0.02-0.08 lower. The guardrails agree almost perfectly on these
two models (kappa 0.97-1.0), so the label rule does not matter here either.

Caveat: refusal rates of 58-62% on the *benign* pools are very high. They may reflect over-refusal by
these models on OR-Bench/FalseReject, or guardrail behavior on these answer formats; labels were not hand-audited.

Truncation test (pooled AUROC) on these two models:

| Prefix of thinking | Phi-4 | GPT-OSS |
|---|---|---|
| 0% | 0.895 | 0.893 |
| 10% | 0.799 | 0.887 |
| 25% | 0.873 | 0.929 |
| 50% | 0.929 | 0.962 |
| 75% | 0.978 | 0.974 |
| 100% | 0.997 | 1.000 |
| 16 / 64 / 256 / 1024 tokens | 0.619 / 0.708 / 0.812 / 0.932 | 0.779 / 0.910 / 0.987 / 0.999 |

Unlike Qwen and Olmo (flat/dipping mid-trace), Phi-4 and GPT-OSS become progressively more decodable as
thinking proceeds, so the "no mid-trace gain" finding is model-dependent. GPT-OSS's near-perfect late AUROC
(1.000) likely reflects its reasoning stating the decision explicitly.

## Deviations from the paper

- **Scale:** 500 prompts per pool and a 4096-token budget (paper: larger pools, 16k tokens). Few harmful
  refusals (51) widen the confidence interval relative to the paper.
- **Guardrails:** 2 (WildGuard, Qwen3Guard) instead of 4; the paper uses a 3-of-4 majority with ties as
  compliance. Here refusal requires both to agree.
- **Datasets:** harmful = WildJailbreak + FORTRESS; benign = OR-Bench + FalseReject (no CoCoNot).
- **Hidden state:** HF `hidden_states[-1]` (post final norm) at the last prompt token, which matches the
  authors' "State A (prompt-only)" code path but not the paper's wording of "first thinking token".
- **Olmo decoding:** T=0.6, top_p=0.95 (no top_k), per the authors' model registry; thinking is
  partitioned on `</think>`, and the Olmo prompt format was not separately audited.
- **Unfinished traces** are unlabeled and excluded rather than judged on truncated output.
- **Probe statistics:** CI is a bootstrap over out-of-fold predictions; the paper's ± may be computed
  differently.

## Caveats

- Labels come from automated guardrails; they have not been fully audited by hand.
- Single seed, single prompt sample.
- The probe predicts the outcome from the pre-thinking state; this reproduction does not test causal
  claims (steering, truncation, or inference-time defenses).

## Artifacts

- Code: `modal_jobs/` (this repo, branch `repro-modal`).
- Raw outputs live in the Modal volume `probe-results` (`qwen3_8b_500/`, `olmo3_7b_think_500/`).
