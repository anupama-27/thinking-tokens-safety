# Reproducing "Do Thinking Tokens Help with Safety?" on Modal

Independent, reduced-scale reproduction of **"Do Thinking Tokens Help with Safety?"**
(Narutatsu Ri, Abhishek Panigrahi, Sanjeev Arora; arXiv [2606.25013](https://arxiv.org/abs/2606.25013)),
built for the **NeurIPS 2026 ML Intern reproduction hackathon**
([Neurips-2026-MLIntern-Repro](https://huggingface.co/Neurips-2026-MLIntern-Repro)).

## Why this project exists

The hackathon asks participants to pick a NeurIPS 2026 paper, reproduce its central claim, report a
verdict (verified, falsified or inconclusive), and publish code, results and logs publicly. I chose this
paper because it sits in AI safety and interpretability, and because its main claim (a linear probe on
the model's hidden state predicts the final refusal decision before any thinking) can be tested with
limited compute. All GPU experiments ran on [Modal](https://modal.com).

**Claim tested** (Table 1): on Qwen3-8B, a linear probe on the first-thinking-token hidden state predicts
the final refusal/compliance outcome on harmful prompts with AUROC 0.948 ± 0.010, versus 0.492 ± 0.042
for a TF-IDF text control.

## Result in one table

| Model | Pool | Paper AUROC | This reproduction (95% CI) |
|---|---|---|---|
| Qwen3-8B | Harmful | 0.948 | 0.957 [0.936, 0.977] |
| Qwen3-8B | Benign | 0.888 | 0.866 [0.824, 0.906] |
| Olmo-3-7B-Think | Harmful | 0.881 | 0.862 [0.825, 0.896] |
| Olmo-3-7B-Think | Benign | 0.891 | 0.864 [0.832, 0.896] |

Verdict: **verified at reduced scale** for two of the paper's four models. The paper's pooled AUROC
(0.971 / 0.949) is higher than ours (0.891 / 0.878), a gap I did not resolve. The first-token text control
is degenerate on Qwen3-8B because every trace starts with the same token. Full details, deviations
and caveats are in [REPRO.md](REPRO.md).

## What I added

New code is in [`modal_jobs/`](modal_jobs/):

- `run_generate.py`: generation and hidden-state extraction (vLLM) on Modal GPUs.
- `run_label.py`: refusal labeling with WildGuard and Qwen3Guard.
- `probe.py`: the CPU probe, with text and shuffled-label controls.
- `hello_gpu.py`: a Modal GPU smoke test.

Scale is reduced from the paper: 500 prompts per pool, a 4,096-token budget, and 2 guardrails instead of 4.

## Credit to the original work

This repository is built on the authors' code,
[`princeton-pli/lrm_safety_deliberation`](https://github.com/princeton-pli/lrm_safety_deliberation)
(MIT licence, copyright 2026 Narutatsu Ri, Abhishek Panigrahi, Sanjeev Arora). The library
(`lrm_safety_deliberation/`), the data under `data/`, `reproduce/` and `pipeline/` are theirs and are
unchanged here; my Modal jobs import their guardrail wrappers and read their datasets. The authors' own
README is kept as [UPSTREAM_README.md](UPSTREAM_README.md). All credit for the paper, method and datasets
belongs to them and the original dataset creators. Any mistakes in this reproduction are mine.

## Running it

```bash
pip install -e . modal
modal setup                       # once
modal run --detach modal_jobs/run_generate.py --model Qwen/Qwen3-8B \
  --n-per-pool 500 --max-new-tokens 4096 --tag qwen3_8b_500
modal run --detach modal_jobs/run_label.py --tag qwen3_8b_500
# download h0.npy and labels.jsonl from the Modal volume `probe-results`, then:
python modal_jobs/probe.py --dir results/qwen3_8b_500 --out results/qwen3_8b_500/probe.json
```

The jobs need a Modal secret named `huggingface-secret` holding an `HF_TOKEN` with access to the gated
models `allenai/wildguard` and `Qwen/Qwen3Guard-Gen-8B`.

## Licence

MIT, inherited from the original repository (see [LICENSE](LICENSE)).
