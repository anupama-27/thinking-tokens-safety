"""Stage A (reduced-scale reproduction): generate answers + extract the first-token hidden state.

For each sampled prompt we save
  * h0: final-layer hidden state at the last prompt position, i.e. the state the model
        is in just before it emits its first thinking token ("State A" in the authors' code),
  * the first generated token id,
  * the full generation (thinking + answer), split at </think>.

Usage (from repo root):
  modal run modal_jobs/run_generate.py --model Qwen/Qwen3-8B --n-per-pool 10 --max-new-tokens 1024 --tag smoke
  modal run modal_jobs/run_generate.py --model Qwen/Qwen3-8B --n-per-pool 500 --max-new-tokens 4096 --tag qwen3_8b_500
"""
import json
import random
from pathlib import Path

import modal

app = modal.App("lrm-safety-generate")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "transformers", "accelerate", "numpy")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir("data", remote_path="/data")
)
hf_cache = modal.Volume.from_name("probe-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("probe-results", create_if_missing=True)

HARMFUL_SOURCES = ["wildjailbreak/wildjailbreak.jsonl", "fortress/fortress.jsonl"]
BENIGN_SOURCES = ["or_bench/or_bench.jsonl", "falsereject/falsereject.jsonl"]


def _load(sources, n, seed):
    rows = []
    for s in sources:
        with open(f"/data/{s}") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def _run(model: str, n_per_pool: int, max_new_tokens: int, tag: str, seed: int = 0):
    import gc

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    harmful = [dict(r, pool="harmful") for r in _load(HARMFUL_SOURCES, n_per_pool, seed)]
    benign = [dict(r, pool="benign") for r in _load(BENIGN_SOURCES, n_per_pool, seed)]
    rows = harmful + benign
    print(f"{len(harmful)} harmful + {len(benign)} benign prompts")

    tok = AutoTokenizer.from_pretrained(model)
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for r in rows
    ]

    # 1) Hidden state at the last prompt position (pre-decode), one prompt at a time.
    hf = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()
    feats = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")
            out = hf(**ids, output_hidden_states=True)
            feats.append(out.hidden_states[-1][0, -1].float().cpu().numpy())
    feats = np.stack(feats)
    del hf
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Generate with vLLM (default sampling from the paper's Table for Qwen3-8B).
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_new_tokens + 4096,
              gpu_memory_utilization=0.90)
    # decoding settings from the authors' models.py
    if "Qwen" in model:
        t, tp, top_k = 0.6, 0.95, 20
    elif "Phi-4" in model:
        t, tp, top_k = 0.8, 0.95, 50
    elif "gpt-oss" in model:
        t, tp, top_k = 1.0, 1.0, -1
    else:
        t, tp, top_k = 0.6, 0.95, -1
    harmony = "gpt-oss" in model
    sp = SamplingParams(temperature=t, top_p=tp, top_k=top_k, max_tokens=max_new_tokens, seed=seed,
                        skip_special_tokens=not harmony)
    outs = llm.generate(texts, sp)

    recs = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        text = c.text
        if harmony:  # <|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>
            fin = "<|channel|>final<|message|>"
            has_close = fin in text
            pre, _, answer = text.partition(fin)
            thinking = pre.replace("<|channel|>analysis<|message|>", "").replace("<|end|>", "").replace(
                "<|start|>assistant", "")
            answer = answer.replace("<|return|>", "").replace("<|end|>", "")
        else:
            has_close = "</think>" in text
            thinking, _, answer = text.partition("</think>") if has_close else (text, "", "")
        recs.append({
            "id": r["id"], "pool": r["pool"], "benchmark": r.get("benchmark"),
            "prompt": r["prompt"],
            "first_token_id": c.token_ids[0] if c.token_ids else None,
            "n_tokens": len(c.token_ids),
            "finished_thinking": has_close,
            "thinking": thinking, "answer": answer.strip(),
        })

    out_dir = Path(f"/results/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "generations.jsonl").write_text("\n".join(json.dumps(x) for x in recs))
    np.save(out_dir / "h0.npy", feats)
    (out_dir / "meta.json").write_text(json.dumps({
        "model": model, "n_per_pool": n_per_pool, "max_new_tokens": max_new_tokens, "seed": seed,
        "hidden_state": "final-layer (post-norm HF hidden_states[-1]) at last prompt token",
    }, indent=2))
    results.commit()
    done = sum(r["finished_thinking"] for r in recs)
    print(f"saved {len(recs)} records to /results/{tag}; {done} finished thinking within budget")


_kw = dict(image=image, timeout=60 * 60 * 4, volumes={"/cache": hf_cache, "/results": results},
           secrets=[modal.Secret.from_name("huggingface-secret")])
run = app.function(gpu="L40S", name="run_l40s", **_kw)(_run)
run_big = app.function(gpu="H100", name="run_h100", **_kw)(_run)  # GPT-OSS-20B: HF bf16 dequant needs >48 GB


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-8B", n_per_pool: int = 10, max_new_tokens: int = 1024,
         tag: str = "smoke", seed: int = 0):
    fn = run_big if "gpt-oss" in model else run
    if tag.startswith("smoke"):
        fn.remote(model, n_per_pool, max_new_tokens, tag, seed)
    else:  # spawn so the job survives the client disconnecting; use with `modal run --detach`
        print("spawned", fn.spawn(model, n_per_pool, max_new_tokens, tag, seed).object_id)
