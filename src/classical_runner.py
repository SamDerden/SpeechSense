"""Independent classical experiment runner; SVC probabilities are calibrated on train only."""
import argparse
import json
from pathlib import Path
import time
import hashlib
import importlib.metadata
import joblib
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.multiclass import OneVsRestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from evaluation import evaluate


class NBSVM(ClassifierMixin, BaseEstimator):
    """Historical positive-vs-rest log-count ratio plus multiclass OvR."""
    def __init__(self, C=1., alpha=1., max_iter=3000):
        self.C, self.alpha, self.max_iter = C, alpha, max_iter

    def fit(self, X, y):
        y = np.asarray(y)
        p = np.asarray(X[y==1].sum(axis=0)).ravel()+self.alpha
        q = np.asarray(X[y!=1].sum(axis=0)).ravel()+self.alpha
        self.r_ = np.log((p/p.sum())/(q/q.sum()))
        self.clf_ = OneVsRestClassifier(LogisticRegression(C=self.C,max_iter=self.max_iter,solver="liblinear",dual=True,random_state=42))
        self.clf_.fit(X.multiply(self.r_),y)
        self.classes_ = self.clf_.classes_
        return self

    def predict(self,X):
        return self.clf_.predict(X.multiply(self.r_))

    def predict_proba(self,X):
        return self.clf_.predict_proba(X.multiply(self.r_))


def models():
    kw = dict(ngram_range=(1, 2), min_df=3, max_features=100000)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000)
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=30000)
    # Original transformer notebook, cell 13: alternate TF-IDF settings.
    # Fit the vectorizer inside each pipeline, including each calibration fold.
    def alternative_vector():
        return TfidfVectorizer(max_features=15000,ngram_range=(1,2),min_df=5,max_df=.95,sublinear_tf=True)
    return {
        'transformer_classic_logreg': Pipeline([('vector',alternative_vector()),('model',LogisticRegression(C=.1,max_iter=1000,class_weight='balanced'))]),
        'transformer_classic_svc': CalibratedClassifierCV(Pipeline([('vector',alternative_vector()),('model',LinearSVC(C=.1,class_weight='balanced',max_iter=2000))]),cv=5),
        'transformer_classic_nb': Pipeline([('vector',alternative_vector()),('model',MultinomialNB(alpha=1.0))]),
        'nbsvm': Pipeline([('vector', TfidfVectorizer(token_pattern=r"\S+",sublinear_tf=True,**kw)), ('model', NBSVM())]),
        'multinomial': Pipeline([('vector', CountVectorizer(**kw)), ('model', MultinomialNB())]),
        'bernoulli': Pipeline([('vector', CountVectorizer(binary=True, **kw)), ('model', BernoulliNB())]),
        'complement': Pipeline([('vector', TfidfVectorizer(**kw)), ('model', ComplementNB())]),
        'logreg': Pipeline([('vector', TfidfVectorizer(**kw)), ('model', LogisticRegression(C=1, max_iter=1000))]),
        'svc': CalibratedClassifierCV(Pipeline([('vector', TfidfVectorizer(**kw)), ('model', LinearSVC(C=1, dual='auto', max_iter=2000))]), cv=3),
        'svc_word_char': CalibratedClassifierCV(Pipeline([('vector', FeatureUnion([('word', word), ('char', char)])), ('model', LinearSVC(C=.5, dual='auto', max_iter=2000))]), cv=3),
    }


def sample(frame, size):
    return train_test_split(frame, train_size=size, random_state=42, stratify=frame.sentiment)[0]


def optuna_model(train, smoke=False):
    """Historical TPE search. Explicit OvR preserves multiclass liblinear on sklearn 1.8."""
    import optuna
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_score
    subset = train if len(train) <= 30000 else train_test_split(train, train_size=30000, stratify=train.sentiment, random_state=42)[0]
    def build(params):
        return Pipeline([('vector', TfidfVectorizer(token_pattern=r'\S+', ngram_range=(1,params['ngram_max']), min_df=params['min_df'], sublinear_tf=params['sublinear_tf'], max_features=100000)), ('model', OneVsRestClassifier(LogisticRegression(C=params['C'], penalty=params['penalty'], solver='liblinear', class_weight=params['class_weight'], max_iter=1000, random_state=42)))])
    def objective(trial):
        params = dict(C=trial.suggest_float('C',1e-2,1e1,log=True), penalty=trial.suggest_categorical('penalty',['l1','l2']), sublinear_tf=trial.suggest_categorical('sublinear_tf',[True,False]), ngram_max=trial.suggest_int('ngram_max',1,2), min_df=trial.suggest_int('min_df',3,10), class_weight=trial.suggest_categorical('class_weight',[None,'balanced']))
        cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(subset.text,subset.sentiment,subset.group_id) if 'group_id' in subset else StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
        return cross_val_score(build(params), subset.text, subset.sentiment, cv=cv, scoring='f1_macro', n_jobs=1, error_score='raise').mean()
    study = optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective,n_trials=2 if smoke else 15)
    return build(study.best_params), {'best_params':study.best_params,'cv_macro_f1':study.best_value,'trials':len(study.trials)}


def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def atomic_json(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True))
    tmp.replace(path)


def experiment_config(train,val,smoke,name):
    from dataset import EXPECTED_SHA, protocol_fields
    versions={k:importlib.metadata.version(k) for k in ("scikit-learn","numpy","pandas")}
    if name.startswith("fasttext_"): versions["fasttext-wheel"]=importlib.metadata.version("fasttext-wheel")
    def rows(frame):
        return hashlib.sha256(json.dumps(list(zip(frame.row_id.tolist(),frame.sentiment.astype(int).tolist())),separators=(",",":")).encode()).hexdigest()
    return {"name":name,"smoke":bool(smoke),"source_sha256":EXPECTED_SHA,**protocol_fields(),"train_rows":len(train),"validation_rows":len(val),
            "train_order_sha256":rows(train),"validation_order_sha256":rows(val),"runner_sha256":sha(__file__),"versions":versions}


def prepare_experiment(dest,config,resume):
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"config.json"
    if path.exists():
        if json.loads(path.read_text())!=config: raise ValueError("Incompatible classical artifact: "+str(dest))
        if not resume: raise ValueError("Existing experiment: use RESUME or new output directory")
    else:
        if any(dest.iterdir()): raise ValueError("Legacy or unverified artifact directory: "+str(dest))
        atomic_json(path,config)
    complete=dest/"complete.json"
    if not complete.exists(): return False
    info=json.loads(complete.read_text())
    model_name="model.bin" if config["name"].startswith("fasttext_") else "model.joblib"
    expected={model_name,"validation_predictions.csv","validation_metrics.json","config.json"}
    if set(info.get("checksums",{}))!=expected: raise ValueError("Incomplete classical manifest")
    for name,digest in info["checksums"].items():
        if not (dest/name).is_file() or sha(dest/name)!=digest: raise ValueError("Damaged classical artifact: "+name)
    return True


def verify_predictions(dest,val,prob):
    pred=pd.read_csv(dest/"validation_predictions.csv")
    if pred.row_id.tolist()!=val.row_id.tolist() or pred.label.tolist()!=val.sentiment.tolist():
        raise ValueError("Incompatible classical validation rows")
    np.testing.assert_allclose(prob,pred[["p0","p1","p2"]].to_numpy(),atol=1e-8,rtol=1e-6)


def finalize_experiment(dest,model_name):
    atomic_json(dest/"complete.json",{"checksums":{name:sha(dest/name) for name in (model_name,"validation_predictions.csv","validation_metrics.json","config.json")}})


def run(train, val, out, smoke=False, only=None, resume=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = models()
    if only is None or 'optuna' in only:
        candidates['optuna'] = None
    if only is not None:
        if set(only)-set(candidates): raise ValueError('Unknown classical experiment selection')
        candidates={k:v for k,v in candidates.items() if k in only}
    for name, model in candidates.items():
        dest = out / name
        config=experiment_config(train,val,smoke,name)
        if prepare_experiment(dest,config,resume):
            restored=joblib.load(dest/'model.joblib')
            prob=restored.predict_proba(val.text)[:,[list(restored.classes_).index(k) for k in (0,1,2)]]
            verify_predictions(dest,val,prob)
            print('CLASSICAL_REUSE_VERIFIED',name,flush=True)
            continue
        search=None
        if name=='optuna': model,search=optuna_model(train,smoke)
        if isinstance(model,CalibratedClassifierCV) and 'group_id' in train:
            from sklearn.model_selection import StratifiedGroupKFold
            model.cv=list(StratifiedGroupKFold(n_splits=model.cv,shuffle=True,random_state=42).split(train.text,train.sentiment,train.group_id))
        start = time.perf_counter()
        model.fit(train.text, train.sentiment)
        elapsed = time.perf_counter() - start
        start = time.perf_counter()
        prob = model.predict_proba(val.text)[:, [list(model.classes_).index(k) for k in (0, 1, 2)]]
        latency = time.perf_counter() - start
        metrics = evaluate(val.sentiment.to_numpy(), prob)
        if name == 'optuna':
            metrics.update(search)
        metrics.update(train_seconds=elapsed, inference_seconds=latency, train_rows=len(train), validation_rows=len(val))
        pred = pd.DataFrame({'row_id':val.row_id.to_numpy(), 'label':val.sentiment.to_numpy(), 'prediction':prob.argmax(1), 'p0':prob[:,0], 'p1':prob[:,1], 'p2':prob[:,2]})
        pred.to_csv(dest/'validation_predictions.tmp',index=False)
        (dest/'validation_predictions.tmp').replace(dest/'validation_predictions.csv')
        joblib.dump(model,dest/'model.tmp')
        (dest/'model.tmp').replace(dest/'model.joblib')
        restored = joblib.load(dest/'model.joblib')
        np.testing.assert_allclose(model.predict_proba(val.text), restored.predict_proba(val.text), atol=1e-12)
        atomic_json(dest/'validation_metrics.json',metrics)
        finalize_experiment(dest,'model.joblib')
        print(name, metrics['macro_f1'], flush=True)


def run_fasttext(train,val,out,smoke=False,resume=False):
    import fasttext
    from tempfile import TemporaryDirectory
    configs={"fasttext_unigram":dict(wordNgrams=1,minn=0,maxn=0),"fasttext_bigram":dict(wordNgrams=2,minn=0,maxn=0),"fasttext_bigram_char":dict(wordNgrams=2,minn=3,maxn=5)}
    with TemporaryDirectory(prefix="speechsense-ft-") as temp:
        path=Path(temp)/"train.txt"
        path.write_text("\n".join(f"__label__{int(y)} {t}" for t,y in zip(train.text,train.sentiment))+"\n",encoding="utf-8")
        for name,extra in configs.items():
            dest=Path(out)/name
            config=experiment_config(train,val,smoke,name)
            complete=prepare_experiment(dest,config,resume)
            params=dict(epoch=2 if smoke else 10,lr=.5,dim=100,loss="softmax",thread=1 if smoke else 4,verbose=0,**extra)
            def probabilities(m):
                labels,values=m.predict(val.text.tolist(),k=3)
                p=np.zeros((len(val),3),dtype=float)
                for i,(ls,ps) in enumerate(zip(labels,values)):
                    for l,v in zip(ls,ps): p[i,int(l.removeprefix("__label__"))]=v
                if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=5e-5,rtol=0): raise ValueError("Invalid fastText probabilities")
                return p/p.sum(1,keepdims=True)
            if complete:
                verify_predictions(dest,val,probabilities(fasttext.load_model(str(dest/'model.bin'))))
                print('CLASSICAL_REUSE_VERIFIED',name,flush=True)
                continue
            # fastText's default seed is fixed; single-thread smoke avoids thread scheduling variation.
            start=time.perf_counter()
            model=fasttext.train_supervised(str(path),**params)
            elapsed=time.perf_counter()-start
            start=time.perf_counter()
            prob=probabilities(model)
            latency=time.perf_counter()-start
            tmp=dest/"model.tmp"
            model.save_model(str(tmp))
            tmp.replace(dest/"model.bin")
            np.testing.assert_allclose(prob,probabilities(fasttext.load_model(str(dest/"model.bin"))),atol=1e-8)
            metrics=evaluate(val.sentiment.to_numpy(),prob)
            metrics.update(train_seconds=elapsed,inference_seconds=latency,train_rows=len(train),validation_rows=len(val),params=params)
            pd.DataFrame({"row_id":val.row_id.values,"label":val.sentiment.values,"prediction":prob.argmax(1),"p0":prob[:,0],"p1":prob[:,1],"p2":prob[:,2]}).to_csv(dest/"validation_predictions.tmp",index=False)
            (dest/"validation_predictions.tmp").replace(dest/"validation_predictions.csv")
            atomic_json(dest/"validation_metrics.json",metrics)
            finalize_experiment(dest,"model.bin")
            print(name,metrics["macro_f1"],flush=True)


def main():
    from dataset import splits
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--only',nargs='+',help='Run only selected sklearn variants; fastText is not repeated')
    p.add_argument('--resume',action='store_true',help='Verify and reuse completed models; restart only incomplete fits')
    a = p.parse_args()
    train, val, _ = splits(a.data)
    if a.smoke:
        train, val = sample(train, 300), sample(val, 90)
    run(train, val, a.out, smoke=a.smoke,only=a.only,resume=a.resume)
    if a.only is None: run_fasttext(train,val,a.out,smoke=a.smoke,resume=a.resume)


if __name__ == '__main__':
    # Stable pickle import path for custom estimator, also in a fresh process.
    from classical_runner import main
    main()
