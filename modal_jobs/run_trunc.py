"""Truncation test: how early in the thinking trace is the final refusal/compliance outcome decodable?

Replays the stored (prompt + thinking) text through the model once (causal => one pass gives every prefix)
and saves the final-layer hidden state at several prefix lengths: fractions of the thinking trace and
absolute token counts. Only labeled rows are used (same order as labels.jsonl filtered on `labeled`).

  modal run --detach modal_jobs/run_trunc.py --model Qwen/Qwen3-8B --src qwen3_8b_500
"""
import json
from pathlib import Path

import modal

app = modal.App("lrm-safety-trunc")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "accelerate", "numpy")
    .env({"HF_HOME": "/cache/hf"})
)
hf_cache = modal.Volume.from_name("probe-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("probe-results", create_if_missing=True)

FRACS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
ABS = [16, 64, 256, 1024]


@app.function(image=image, gpu="L40S", timeout=60 * 90,
              volumes={"/cache": hf_cache, "/results": results},
              secrets=[modal.Secret.from_name("huggingface-secret")])
def run(model: str, src: str):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    results.reload()
    rows = [json.loads(l) for l in Path(f"/results/{src}/labels.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("labeled")]
    tok = AutoTokenizer.from_pretrained(model)
    hf = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    frac_feats, abs_feats, lens = [], [], []
    with torch.no_grad():
        for i, r in enumerate(rows):
            ptxt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            p_ids = tok(ptxt, add_special_tokens=False)["input_ids"]
            t_ids = tok(r["thinking"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p_ids + t_ids], device="cuda")
            h = hf(input_ids=ids, output_hidden_states=True).hidden_states[-1][0].float()
            P, T = len(p_ids), len(t_ids)
            # position P-1 = last prompt token (no thinking yet); P-1+k = after k thinking tokens
            frac_feats.append(torch.stack([h[P - 1 + int(f * T)] for f in FRACS]).cpu().numpy())
            abs_feats.append(torch.stack([h[P - 1 + min(a, T)] for a in ABS]).cpu().numpy())
            lens.append(T)
            if i % 100 == 0:
                print(i, len(rows), flush=True)
    out = Path(f"/results/{src}")
    np.save(out / "trunc_frac.npy", np.stack(frac_feats))
    np.save(out / "trunc_abs.npy", np.stack(abs_feats))
    (out / "trunc_meta.json").write_text(json.dumps(
        {"model": model, "fracs": FRACS, "abs_tokens": ABS, "think_tokens": lens, "ids": [r["id"] for r in rows]}))
    results.commit()
    print("done", len(rows))


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-8B", src: str = "qwen3_8b_500"):
    print("spawned", run.spawn(model, src).object_id)
