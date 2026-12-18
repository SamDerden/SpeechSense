"""SpeechSense V2: combine three frozen Validation prediction exports; never open Test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

FAMILIES = ("classical", "neural", "transformer")
CLASSES = ("neutral", "positive", "negative")
V2_SPLIT_SHA = "6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61"
V2_VAL_IDS_SHA = "4c30c7a1b4a639d38898b8b6815e8e73412644bc7df0ea192e6022bb583cd2c3"
V2_VALIDATION_SIZE = 33599
V2_CLASS_COUNTS = (7739, 17075, 8785)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verified_csv(root, spec, cols):
    path = (root / spec["path"]).resolve()
    if root not in path.parents or path.suffix.lower() != ".csv":
        raise ValueError("CSV must be inside the manifest directory")
    if sha(path) != spec["sha256"]:
        raise ValueError(f"{path.name}: SHA-256 mismatch")
    df = pd.read_csv(path, dtype={"row_id": "string"}, usecols=cols)
    if df.row_id.isna().any() or df.row_id.str.strip().eq("").any() or df.row_id.duplicated().any():
        raise ValueError(f"{path.name}: missing or duplicate row_id")
    if not df.label.isin([0, 1, 2]).all():
        raise ValueError(f"{path.name}: invalid label; expected 0/1/2")
    return df.set_index("row_id").sort_index()

def load_bundle(path):
    path = Path(path).resolve()
    m = json.loads(path.read_text())
    if m.get("split") != "validation" or m.get("split_sha256") != V2_SPLIT_SHA:
        raise ValueError("Only frozen SpeechSense V2 Validation is accepted; never supply Test")
    if tuple(m.get("class_order", ())) != CLASSES:
        raise ValueError("Class order must be neutral, positive, negative")
    if set(m.get("models", {})) != set(FAMILIES):
        raise ValueError("Exactly one model per family is required")
    base = verified_csv(path.parent, m["validation_index"], ["row_id", "label", "group_id"])
    if len(base) != V2_VALIDATION_SIZE or tuple(np.bincount(base.label.astype(int), minlength=3)) != V2_CLASS_COUNTS:
        raise ValueError("Validation index does not match frozen V2 count and class distribution")
    if not base.index.str.fullmatch(r"[0-9]+").all() or base.group_id.isna().any():
        raise ValueError("Invalid frozen Validation row or group identifiers")
    ids_sha = hashlib.sha256("\n".join(sorted(base.index,key=int)).encode()).hexdigest()
    if ids_sha != V2_VAL_IDS_SHA:
        raise ValueError("Frozen Validation row-id SHA-256 mismatch")
    pred = []
    for family in FAMILIES:
        spec = m["models"][family]
        if not spec.get("model_id") or not spec.get("source"):
            raise ValueError(f"{family}: record experiment/weight identity and provenance")
        df = verified_csv(path.parent, spec, ["row_id", "label", "p0", "p1", "p2"])
        if not df.index.equals(base.index) or not np.array_equal(df.label, base.label):
            raise ValueError(f"{family}: rows or labels do not match frozen Validation index")
        p = df[["p0", "p1", "p2"]].to_numpy(dtype=float)
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-4, rtol=0):
            raise ValueError(f"{family}: invalid probabilities")
        pred.append(p / p.sum(1, keepdims=True))
    return m, base.label.to_numpy(dtype=np.int64), np.stack(pred), base.group_id.to_numpy()

def scores(y, pred):
    cm = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)
    tp = cm.diagonal()
    actual, predicted = cm.sum(1), cm.sum(0)
    div = lambda x, d: np.divide(x, d, out=np.zeros(3, dtype=float), where=d != 0)
    p, r, f = div(tp, predicted), div(tp, actual), div(2 * tp, actual + predicted)
    return {"macro_f1": float(f.mean()), "weighted_f1": float(f @ actual / actual.sum()),
            "accuracy": float(tp.sum()/actual.sum()), "confusion_matrix": cm.tolist(),
            "classes": {n: {"f1": float(f[i]), "precision": float(p[i]), "recall": float(r[i]),
                            "support": int(actual[i])} for i,n in enumerate(CLASSES)}}

def run(y, p, groups, k=5, resolution=20, seed=42):
    if resolution < 2 or resolution > 60:
        raise ValueError("Grid resolution must be 2–60")
    candidates = [(i/resolution,j/resolution,(resolution-i-j)/resolution)
                  for i in range(resolution+1) for j in range(resolution-i+1)]
    equal = (1/3,)*3
    if equal not in candidates:
        candidates.append(equal)
    def decide(w, a):
        return (w[0]*a[0]+w[1]*a[1]+w[2]*a[2]).argmax(1)
    def select(yt, pt):
        # If equally good, favor more balanced weights and then a stable fixed ordering.
        return max(candidates, key=lambda w: (
            round(scores(yt, decide(w, pt))["macro_f1"], 12),
            -sum((x-1/3)**2 for x in w), w))
    oof = np.full(len(y), -1, dtype=int)
    folds = []
    for fit, hold in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups):
        if set(groups[fit]) & set(groups[hold]):
            raise ValueError("Group leakage across weight-tuning folds")
        w = select(y[fit], p[:,fit])
        oof[hold] = decide(w, p[:,hold])
        folds.append({"holdout_n": len(hold), "weights": dict(zip(FAMILIES,w)), "metrics": scores(y[hold],oof[hold])})
    assert (oof >= 0).all()
    fixed = select(y,p)
    single = {n:scores(y,p[i].argmax(1)) for i,n in enumerate(FAMILIES)}
    equal_metrics=scores(y, decide(equal,p))
    crossfit=scores(y,oof)
    strongest=max(single,key=lambda n:single[n]["macro_f1"])
    return {"validation_n":len(y), "folds_count":k, "seed":seed, "grid_candidates":len(candidates),
            "single":single, "equal_weights":equal_metrics, "tuned_cross_fit":crossfit,
            "tuned_vs_best_single_macro_f1":crossfit["macro_f1"]-single[strongest]["macro_f1"],
            "fold_results":folds, "best_single_family":strongest,
            "recommended_fixed_weights":dict(zip(FAMILIES,fixed)),
            "full_validation_fit_optimistic":scores(y,decide(fixed,p)),
            "caveat":"Cross-fitting reduces weight-tuning optimism only. Family/model selection on the same Validation can still bias all comparisons. No Test run."}

def synthetic_check():
    rng=np.random.default_rng(42)
    y=np.tile(np.arange(3), 150)
    p=np.stack([rng.dirichlet([1,1,1],len(y)) for _ in FAMILIES])
    for i, t in enumerate(y):
        p[i%3,i]=np.eye(3)[t]*0.98+0.02/3
    p /= p.sum(2, keepdims=True)
    r=run(y,p,np.repeat(np.arange(150),3))
    assert r["validation_n"] == 450 and r["grid_candidates"] == 232
    assert np.isclose(sum(r["recommended_fixed_weights"].values()),1)
    assert r["tuned_cross_fit"]["macro_f1"] > r["single"]["classical"]["macro_f1"]
    return {"status":"PASS", "synthetic_rows":450, "label_order":CLASSES, "grid_candidates":232,
            "notice":"Synthetic software validation only; not a SpeechSense metric."}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest")
    parser.add_argument("--output",default="mixed_ensemble_validation.json")
    parser.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    if args.self_check:
        print(json.dumps(synthetic_check(),ensure_ascii=False,indent=2))
        return
    if not args.manifest:
        parser.error("--manifest or --self-check required")
    manifest,y,p,groups=load_bundle(args.manifest)
    results=run(y,p,groups)
    results["provenance"]={"split_sha256":manifest["split_sha256"],"class_order":manifest["class_order"],
                           "manifest_sha256":sha(args.manifest),"models":manifest["models"]}
    Path(args.output).write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    print(f"Saved {args.output}")

if __name__=="__main__":
    main()
