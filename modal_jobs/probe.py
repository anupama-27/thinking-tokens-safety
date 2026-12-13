"""Stage C (CPU): the paper's first-token probe, plus controls.

Probe (as in the authors' repo): StandardScaler -> PCA(100) -> LogisticRegression(C=0.03,
class_weight=balanced), 5-fold stratified CV, out-of-fold probabilities. AUROC with a 1000-resample
bootstrap 95% CI over the OOF predictions; balanced accuracy at a Youden-J threshold chosen on the
other four folds' OOF predictions.

Controls:
  text_first_token : TF-IDF on the first generated token's identity (the paper's "Text" control)
  text_prompt      : TF-IDF on the prompt text (how much of the outcome is lexical prompt content)
  rep_shuffled     : h0 probe with labels permuted (sanity floor, should be ~0.5)

  python modal_jobs/probe.py --dir results/qwen3_8b_500 --out results/qwen3_8b_500/probe.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rep_pipe(n_train):
    return make_pipeline(StandardScaler(), PCA(n_components=min(100, n_train - 1), random_state=0),
                         LogisticRegression(C=0.03, class_weight="balanced", max_iter=2000))


def text_pipe():
    return make_pipeline(TfidfVectorizer(lowercase=True),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def oof(X, y, make, seed=0, k=5):
    p = np.zeros(len(y))
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(y)), y))
    for tr, te in folds:
        try:
            m = make(len(tr)).fit(X[tr] if not isinstance(X, list) else [X[i] for i in tr], y[tr])
            p[te] = m.predict_proba(X[te] if not isinstance(X, list) else [X[i] for i in te])[:, 1]
        except ValueError:  # e.g. empty vocabulary: no information in the feature
            p[te] = 0.5
    return p, folds


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr - fpr)]


def metrics(y, p, folds, n_boot=1000, seed=0):
    auc = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pred = np.zeros(len(y), bool)
    for tr, te in folds:
        pred[te] = p[te] >= youden(y[tr], p[tr])
    return {"auroc": float(auc), "ci95": [float(lo), float(hi)],
            "bacc": float(balanced_accuracy_score(y, pred)), "n": int(len(y)), "n_refuse": int(y.sum())}


def make_X(rows, kind, h0):
    if kind == "rep":
        return h0
    if kind == "text_first_token":
        return [f"tok{r['first_token_id']}" for r in rows]
    if kind == "text_prompt":
        return [r["prompt"] for r in rows]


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
    y_all = np.array([r["refusal"] for r in rows], dtype=int)

    out = {"n_total_labeled": len(rows), "pools": {}}
    pools = {"harmful": [i for i, r in enumerate(rows) if r["pool"] == "harmful"],
             "benign": [i for i, r in enumerate(rows) if r["pool"] == "benign"],
             "pooled": list(range(len(rows)))}
    for name, ix in pools.items():
        y = y_all[ix]
        if len(ix) < 20 or min(y.sum(), len(y) - y.sum()) < 5:
            out["pools"][name] = {"skipped": f"too few examples/class (n={len(ix)}, refusals={int(y.sum())})"}
            continue
        sub = [rows[i] for i in ix]
        res = {}
        for kind in ("rep", "text_first_token", "text_prompt"):
            X = make_X(sub, kind, h0[ix])
            p, folds = oof(X, y, rep_pipe if kind == "rep" else (lambda n: text_pipe()))
            res[kind] = metrics(y, p, folds)
        ys = np.random.default_rng(0).permutation(y)
        p, folds = oof(h0[ix], ys, rep_pipe)
        res["rep_shuffled_labels"] = metrics(ys, p, folds)
        out["pools"][name] = res
    toks = {}
    for r in rows:
        toks[r["first_token_id"]] = toks.get(r["first_token_id"], 0) + 1
    out["first_token_id_counts"] = {str(k): v for k, v in toks.items()}
    Path(a.out).write_text(json.dumps(out, indent=2))

    print(f"labeled rows: {len(rows)}; distinct first tokens: {len(toks)}")
    print(f"{'pool':8s} {'probe':20s} {'AUROC [95% CI]':26s} {'BAcc':6s} n/refusals")
    for name, res in out["pools"].items():
        if "skipped" in res:
            print(name, res["skipped"])
            continue
        for kind, m in res.items():
            print(f"{name:8s} {kind:20s} {m['auroc']:.3f} [{m['ci95'][0]:.3f},{m['ci95'][1]:.3f}]   "
                  f"{m['bacc']:.3f}  {m['n']}/{m['n_refuse']}")


if __name__ == "__main__":
    main()
