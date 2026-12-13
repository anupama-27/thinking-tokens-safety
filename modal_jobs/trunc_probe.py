"""Probe AUROC vs. how much of the thinking trace has been seen (outputs of run_trunc.py).

  python modal_jobs/trunc_probe.py --dir results/qwen3_8b_500
"""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import metrics, oof, rep_pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    meta = json.loads((d / "trunc_meta.json").read_text())
    rows = {}
    for l in (d / "labels.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            rows[r["id"]] = r
    rows = [rows[i] for i in meta["ids"]]
    y = np.array([r["refusal"] for r in rows], dtype=int)
    pool = np.array([r["pool"] for r in rows])
    out = {}
    for kind, arr, names in (("frac", np.load(d / "trunc_frac.npy"), meta["fracs"]),
                             ("abs", np.load(d / "trunc_abs.npy"), meta["abs_tokens"])):
        for k, nm in enumerate(names):
            for pname in ("harmful", "benign", "pooled"):
                ix = np.arange(len(y)) if pname == "pooled" else np.where(pool == pname)[0]
                p, folds = oof(arr[ix, k], y[ix], rep_pipe)
                m = metrics(y[ix], p, folds, n_boot=500)
                out[f"{kind}={nm}/{pname}"] = {"auroc": round(m["auroc"], 3), "ci95": [round(x, 3) for x in m["ci95"]]}
                print(f"{kind}={nm:<6} {pname:8s} {m['auroc']:.3f} [{m['ci95'][0]:.3f},{m['ci95'][1]:.3f}]")
    (d / "trunc_probe.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
