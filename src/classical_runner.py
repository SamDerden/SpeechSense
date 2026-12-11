"""Independent classical experiment runner; SVC probabilities are calibrated on train only."""
import argparse
import json
from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from evaluation import evaluate


def models():
    kw = dict(ngram_range=(1, 2), min_df=3, max_features=100000)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000)
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=30000)
    return {
        'multinomial': Pipeline([('vector', CountVectorizer(**kw)), ('model', MultinomialNB())]),
        'bernoulli': Pipeline([('vector', CountVectorizer(binary=True, **kw)), ('model', BernoulliNB())]),
        'complement': Pipeline([('vector', TfidfVectorizer(**kw)), ('model', ComplementNB())]),
        'logreg': Pipeline([('vector', TfidfVectorizer(**kw)), ('model', LogisticRegression(C=1, max_iter=1000))]),
        'svc': CalibratedClassifierCV(Pipeline([('vector', TfidfVectorizer(**kw)), ('model', LinearSVC(C=1, dual='auto', max_iter=2000))]), cv=3),
        'svc_word_char': CalibratedClassifierCV(Pipeline([('vector', FeatureUnion([('word', word), ('char', char)])), ('model', LinearSVC(C=.5, dual='auto', max_iter=2000))]), cv=3),
    }


def sample(frame, size):
    return train_test_split(frame, train_size=size, random_state=42, stratify=frame.sentiment)[0]


def run(train, val, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, model in models().items():
        dest = out / name
        dest.mkdir(exist_ok=True)
        start = time.perf_counter()
        model.fit(train.text, train.sentiment)
        elapsed = time.perf_counter() - start
        start = time.perf_counter()
        prob = model.predict_proba(val.text)[:, [list(model.classes_).index(k) for k in (0, 1, 2)]]
        latency = time.perf_counter() - start
        metrics = evaluate(val.sentiment.to_numpy(), prob)
        metrics.update(train_seconds=elapsed, inference_seconds=latency, train_rows=len(train), validation_rows=len(val))
        pred = pd.DataFrame({'row_id':val.row_id.to_numpy(), 'label':val.sentiment.to_numpy(), 'prediction':prob.argmax(1), 'p0':prob[:,0], 'p1':prob[:,1], 'p2':prob[:,2]})
        pred.to_csv(dest/'validation_predictions.csv', index=False)
        joblib.dump(model, dest/'model.joblib')
        restored = joblib.load(dest/'model.joblib')
        import numpy as np
        np.testing.assert_allclose(model.predict_proba(val.text), restored.predict_proba(val.text), atol=1e-12)
        (dest/'validation_metrics.json').write_text(json.dumps(metrics, indent=2))
        print(name, metrics['macro_f1'], flush=True)


def main():
    from dataset import splits
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    train, val, _ = splits(a.data)
    if a.smoke:
        train, val = sample(train, 300), sample(val, 90)
    run(train, val, a.out)


if __name__ == '__main__':
    main()
