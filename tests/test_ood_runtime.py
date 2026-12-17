"""Synthetic, actually fitted estimators; never a quality benchmark for user data."""
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression

from server import app as api
from src.ood_portable import PortableOOD, verified_artifact_bytes
from telegram_bot.bot import render_result

TEXTS = ["Спасибо за ответ", "Мне плохо", "Отличный результат", "Всё нормально",
         "SELECT id FROM users", "foo bar baz", "shsh 12345", "%%% @@@", "Не понравилось",
         "Good morning", "Я очень рада", "Мне нравится новый Python"]
LABELS = [0,0,0,0,1,1,1,1,0,1,0,0]
PROBES = TEXTS + ["СПАСИБО!!! 😊", "Мне плохо 😔", "Всё нормально " * 580,
                  "xyz xyz xyz", "Хорошо", "не понравилось", "Мне нравится Python"]


def trained_artifact(tmp_path, dual=True):
    # Deterministic local training, no private text or external model downloads.
    vectors = [TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)]
    if dual:
        vectors.append(TfidfVectorizer(analyzer="char", ngram_range=(3,5), norm="l1"))
    union = FeatureUnion([(str(i),v) for i,v in enumerate(vectors)])
    x = union.fit_transform(TEXTS)
    clf = LogisticRegression(solver="liblinear",random_state=42).fit(x,LABELS)
    features=[]
    for vector in vectors:
        params=vector.get_params()
        features.append({"vocabulary": {k:int(i) for k,i in vector.vocabulary_.items()},
                         "idf":vector.idf_.tolist(),
                         "params":{k:params[k] for k in ("analyzer","ngram_range","token_pattern","lowercase","sublinear_tf","norm")}})
    data={"format":"speechsense-ood-logreg-v1","classes":[0,1],"threshold":.5,
          "policy":"model_only","production_eligible":False,"rule_vocabulary":[],
          "features":features,"coef":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0])}
    path=tmp_path/"fixture.json"
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), union, clf


@pytest.mark.parametrize("dual",[False,True])
def test_fit_export_reload_parity_and_concurrency(tmp_path,dual):
    path,sha,union,clf=trained_artifact(tmp_path,dual)
    reference=clf.predict_proba(union.transform(PROBES))
    artifact=PortableOOD.load(path,sha)
    got=artifact.predict_proba(PROBES)
    assert np.max(np.abs(got-reference)) < 1e-10
    assert np.array_equal(got[:,1]>.5,reference[:,1]>.5)
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel=list(pool.map(artifact.reason,PROBES*10))
    assert parallel==[artifact.reason(t) for t in PROBES*10]
    assert np.array_equal(PortableOOD.load(path,sha).predict_proba(PROBES),got)
    with pytest.raises(ValueError,match="production approval"):
        api.load_ood_component(path,sha,"portable-v1")


def test_bounded_verified_artifact_and_duplicate_keys(tmp_path):
    path,sha,_,_=trained_artifact(tmp_path)
    assert verified_artifact_bytes(path,sha)==path.read_bytes()
    with pytest.raises(ValueError,match="checksum"):
        verified_artifact_bytes(path,"0"*64)
    link=tmp_path/"symlink.json"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        verified_artifact_bytes(link,sha)
    oversized=tmp_path/"oversized.json"
    with oversized.open("wb") as stream:
        stream.truncate(30_000_001)
    with pytest.raises(ValueError,match="bounded"):
        verified_artifact_bytes(oversized,sha)
    raw=path.read_text().replace('"threshold": 0.5','"threshold": 0.5, "threshold": 0.9')
    path.write_text(raw)
    with pytest.raises(ValueError,match="Duplicate"):
        PortableOOD.load(path,hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("field,value",[
    ("classes",[False,True]),("threshold","0.5"),("features",[]),
    ("coef",[float("nan")]),("intercept",float("inf")),
    ("rule_vocabulary","word"),("production_eligible","true"),
])
def test_malformed_model_rejected(tmp_path,field,value):
    path,_,_,_=trained_artifact(tmp_path)
    data=json.loads(path.read_text())
    data[field]=value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        PortableOOD.load(path,hashlib.sha256(path.read_bytes()).hexdigest())


def test_overload_recovery_and_ood_short_circuit(monkeypatch):
    # Hold the single inference slot intentionally; accept/reject statuses are not guessed.
    monkeypatch.setattr(api,"MAX_REQUEST_WAIT_SECONDS",.25)
    entered,release=threading.Event(),threading.Event()
    calls=[]
    def ood_reason(text):
        return "foreign_or_translit" if text=="English only" else None
    def sentiment(text):
        calls.append(text)
        if text=="Первый":
            entered.set()
            assert release.wait(5)
        return (.1,.8,.1)
    runtime=api.Runtime(sentiment,lambda t:False,"fixture",lambda path:"Спасибо",
                        ood_reason=ood_reason,ood_artifact_sha="a"*64)
    with TestClient(api.create_app(runtime)) as client, ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(client.post,"/v1/predict/text",json={"text":"Первый"})
        try:
            assert entered.wait(5)
            busy=client.post("/v1/predict/text",json={"text":"Второй"})
            assert busy.status_code==503 and busy.json()["status"]=="service_unavailable"
        finally:
            release.set()
        assert first.result(timeout=5).json()["status"]=="ok"
        ood=client.post("/v1/predict/text",json={"text":"English only"}).json()
        assert ood["status"]=="ood" and ood["sentiment_id"] is None
        assert "вне целевого домена" in render_result(ood)
        assert client.post("/v1/predict/text",json={"text":"Спасибо!"}).json()["status"]=="ok"
        assert calls==["Первый","Спасибо!"]
        metrics=client.get("/metrics").text
        assert 'speechsense_model_ready{kind="ood"} 1.0' in metrics
        assert 'speechsense_ood_artifact_info{sha256="'+("a"*64)+'"} 1.0' in metrics
        assert 'speechsense_active_requests 0.0' in metrics
        assert "English only" not in metrics


@pytest.mark.parametrize("status",["ood","invalid_input","asr_error","model_error","service_unavailable"])
def test_bot_error_status_does_not_render_neutral(status):
    rendered=render_result({"status":status,"sentiment":None,"probabilities":None})
    assert "Тональность: Нейтральная" not in rendered
    assert "Результат анализа" not in rendered
    assert rendered


def test_measured_fitted_fixture(tmp_path,capsys):
    from src.ood_validation import measure,evaluation
    path,sha,union,clf=trained_artifact(tmp_path)
    started=time.perf_counter()
    artifact=PortableOOD.load(path,sha)
    load_seconds=time.perf_counter()-started
    reference=clf.predict_proba(union.transform(PROBES))[:,1]
    result,_,_=measure(artifact,PROBES,(reference,(reference>.5).astype(int)))
    result.update({"scope":"trained_synthetic_fixture_only","load_seconds":load_seconds})
    assert result["parity"]["pass"] and result["parallel_equal"]
    assert result["single_latency_ms"]["p99"]<1000  # broad regression guard, not a production SLO
    assert evaluation([0,1],[.1,.9],[0,1])["macro_f1"]==1
    with capsys.disabled():
        print("OOD_RUNTIME_MEASUREMENT "+json.dumps(result,allow_nan=False))
