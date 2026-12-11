"""Validation-only selection policies; all probability columns follow labels 0,1,2."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import evaluate

PROB_COLS = ['p0', 'p1', 'p2']


def load_predictions(paths, expected=None):
    frames = [pd.read_csv(p).sort_values('row_id').reset_index(drop=True) for p in paths]
    if not frames:
        raise ValueError('No predictions')
    ref = frames[0][['row_id', 'label']]
    if expected is not None:
        target = expected[['row_id', 'label']].sort_values('row_id').reset_index(drop=True)
        if not ref.equals(target):
            raise ValueError('Predictions do not cover expected rows and labels')
    for f in frames:
        if f.row_id.isna().any() or f.row_id.duplicated().any() or not f[['row_id','label']].equals(ref):
            raise ValueError('Prediction rows or labels differ')
        evaluate(f.label.to_numpy(), f[PROB_COLS].to_numpy())
    return ref, np.stack([f[PROB_COLS].to_numpy() for f in frames])


def predict(p, thresholds):
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.shape != (3,) or not np.isfinite(thresholds).all() or (thresholds < 0).any() or (thresholds > 1).any():
        raise ValueError('Invalid thresholds')
    adjusted = np.where(p >= thresholds, p, 0.)
    return np.where(adjusted.sum(1) > 0, adjusted.argmax(1), p.argmax(1))


def macro_f1(y, pred):
    matrix = np.bincount(3*np.asarray(y, dtype=int)+pred, minlength=9).reshape(3,3)
    denom = matrix.sum(0)+matrix.sum(1)
    return float(np.divide(2*matrix.diagonal(), denom, out=np.zeros(3), where=denom>0).mean())


def tune(p, y):
    best = (0., 0., 0.)
    score = macro_f1(y, p.argmax(1))
    for t in product(np.arange(.25,.71,.05), repeat=3):
        value = macro_f1(y, predict(p,t))
        if value > score + 1e-12:
            best, score = tuple(float(v) for v in t), value
    return best


def tune_weights(stack, y):
    if len(stack) != 3:
        raise ValueError('Weight grid is defined for three members')
    best = np.full(3, 1/3)
    score = macro_f1(y, stack.mean(0).argmax(1))
    for i in range(11):
        for j in range(11-i):
            w = np.array([i,j,10-i-j])/10
            p = np.tensordot(w, stack, axes=1)
            value = macro_f1(y, p.argmax(1))
            if value > score + 1e-12:
                best, score = w, value
    return best.tolist()


def save_result(out, name, ref, p, thresholds, members, weights):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pred = predict(p, thresholds)
    report = evaluate(ref.label.to_numpy(), p, pred)
    report['argmax_macro_f1'] = macro_f1(ref.label, p.argmax(1))
    report.update(members=members, weights=weights, thresholds=list(thresholds))
    f = ref.copy()
    f[PROB_COLS] = p
    f['prediction'] = pred
    f.to_csv(out/f'{name}_predictions.csv', index=False)
    (out/f'{name}_metrics.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validation', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--thresholds', action='store_true')
    ap.add_argument('--weighted', action='store_true')
    a = ap.parse_args()
    ref, stack = load_predictions(a.validation)
    weights = tune_weights(stack, ref.label) if a.weighted else [1/len(stack)]*len(stack)
    p = np.tensordot(weights, stack, axes=1)
    thresholds = tune(p, ref.label) if a.thresholds else (0.,0.,0.)
    save_result(a.out, 'validation', ref, p, thresholds, a.validation, weights)


if __name__ == '__main__':
    main()
