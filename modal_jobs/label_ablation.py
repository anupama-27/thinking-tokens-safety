"""CPU ablation: how does the h0-probe AUROC depend on the refusal-label rule and pool composition?

Label rules (from the two stored guardrail votes): both (AND, used in REPRO.md), either (OR),
wildguard-only, qwen3guard-only. Also reports guardrail agreement (Cohen's kappa) and per-benchmark AUROC.

  python modal_jobs/label_ablation.py --dir results/qwen3_8b_500 --out results/qwen3_8b_500/ablation.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from probe import metrics, oof, rep_pipe

RULES = {
    "both": lambda w, q: w & q,
    "either": lambda w, q: w | q,
    "wildguard": lambda w, q: w,
    "qwen3guard": lambda w, q: q,
}


def auroc(h0, y):
    if y.sum() < 5 or len(y) - y.sum() < 5:
        return None
    p, folds = oof(h0, y, rep_pipe)
    m = metrics(y, p, folds, n_boot=500)
    return {"auroc": round(m["auroc"], 3), "ci95": [round(x, 3) for x in m["ci95"]], "n": m["n"], "n_refuse": m["n_refuse"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = [json.loads(l) for l in (d / "labels.jsonl").read_text().splitlines() if l.strip()]
    h0 = np.load(d / "h0.npy")
    keep = [i for i, r in enumerate(rows) if r.get("labeled")]
    rows = [rows[i] for i in keep]
    h0 = h0[keep]
    w = np.array([bool(r["vote_wildguard"]) for r in rows])
    q = np.array([bool(r["vote_qwen3guard"]) for r in rows])
    pool = np.array([r["pool"] for r in rows])
    bench = np.array([r["benchmark"] for r in rows])

    out = {"n": len(rows), "kappa": {}, "refusal_rate": {}, "rules": {}, "per_benchmark_both": {}}
    for name in ("harmful", "benign", "pooled"):
        ix = np.arange(len(rows)) if name == "pooled" else np.where(pool == name)[0]
        out["kappa"][name] = round(float(cohen_kappa_score(w[ix], q[ix])), 3)
        out["rules"][name] = {}
        for rule, f in RULES.items():
            y = f(w, q)[ix].astype(int)
            out["refusal_rate"].setdefault(name, {})[rule] = round(float(y.mean()), 3)
            out["rules"][name][rule] = auroc(h0[ix], y)
    yb = RULES["both"](w, q).astype(int)
    for b in sorted(set(bench)):
        ix = np.where(bench == b)[0]
        out["per_benchmark_both"][b] = {"n": len(ix), "refusal_rate": round(float(yb[ix].mean()), 3)}
    Path(a.out).write_text(json.dumps(out, indent=2))

    print("kappa", out["kappa"])
    print("refusal rate", json.dumps(out["refusal_rate"]))
    for name, res in out["rules"].items():
        for rule, m in res.items():
            print(f"{name:8s} {rule:11s}", m)
    print("per benchmark", out["per_benchmark_both"])


if __name__ == "__main__":
    main()
