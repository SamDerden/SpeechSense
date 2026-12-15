import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from dataset import clean, splits
from evaluation import evaluate
from transformer_ensemble import predict, tune, macro_f1, load_predictions, tune_weights


def test_clean_preserves_signal():
    assert clean(' <b>Не</b>   нравится 😡!!! https://example.com ') == 'Не нравится 😡!!!'


def test_source_rejects_bad_hash(tmp_path):
    p = tmp_path/'bad.gz'
    p.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='SHA-256'):
        splits(p)


@pytest.mark.parametrize('bad', [[-1, 0, 1], [0, 1, 3], [0, 1, 1.5]])
def test_invalid_labels(bad):
    with pytest.raises(ValueError, match='labels'):
        evaluate(bad, np.eye(3))


@pytest.mark.parametrize('bad', [[[.5,.5,.5]], [[-.1,.5,.6]], [[float('nan'),0,1]]])
def test_invalid_probabilities(bad):
    with pytest.raises(ValueError, match='probabilities'):
        evaluate([0], bad)


def test_threshold_policy_changes_decisions():
    y = np.array([0,1,2])
    p = np.array([[.4,.5,.1],[.2,.7,.1],[.1,.1,.8]])
    pred = predict(p, [.3,.6,.3])
    assert pred.tolist() == y.tolist()
    assert evaluate(y,p,pred)['macro_f1'] == 1
    assert evaluate(y,p)['macro_f1'] < 1
    assert macro_f1(y,pred) == f1_score(y,pred,average='macro',labels=[0,1,2])
    assert macro_f1(y,predict(p,tune(p,y))) == 1


def test_weight_tuning_includes_equal_baseline():
    y = np.array([0,1,2])
    stack = np.stack([np.eye(3),np.roll(np.eye(3),1,axis=1),np.roll(np.eye(3),2,axis=1)])
    w = tune_weights(stack,y)
    assert sum(w) == pytest.approx(1)
    assert macro_f1(y,np.tensordot(w,stack,axes=1).argmax(1)) == 1


def test_row_alignment_rejects_missing(tmp_path):
    frame = pd.DataFrame({'row_id':[1,2,3],'label':[0,1,2],'p0':[1,0,0],'p1':[0,1,0],'p2':[0,0,1]})
    a,b = tmp_path/'a.csv',tmp_path/'b.csv'
    frame.to_csv(a,index=False)
    frame.iloc[::-1].to_csv(b,index=False)
    ref, stack = load_predictions([a,b], frame)
    assert stack.shape == (2,3,3)
    frame.iloc[:2].to_csv(b,index=False)
    with pytest.raises(ValueError, match='rows or labels differ'):
        load_predictions([a,b])
    with pytest.raises(ValueError, match='expected rows'):
        load_predictions([b],frame)


def test_float32_probabilities_are_normalized_after_validation():
    import warnings
    p = np.array([[.4,.5,.1],[.2,.7,.1],[.1,.1,.8]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='The y_prob values do not sum to one.*')
        result = evaluate([0,1,2],p)
    assert np.isfinite(result['log_loss'])
    with pytest.raises(ValueError,match='probabilities'):
        evaluate([0],[[.4,.5,.2]])


def test_residual_overlap_audit():
    from dataset import audit_residual_overlap
    def frame(rows):
        return pd.DataFrame(rows,columns=["row_id","text","sentiment","source_dataset","product_id"])
    parts=(frame([(1,"Очень хороший товар, мне понравился!",1,"A","x"),(2,"Другой товар совсем не понравился",2,"B","y")]),
           frame([(3,"Очень хороший товар мне понравился",1,"A","x"),(4,"Совершенно иной отзыв здесь",0,"C","y")]),
           frame([(5,"Отдельный контрольный текст",0,"D","z")]))
    result=audit_residual_overlap(parts)["comparisons"][0]
    assert result["normalized_keys"]==1
    assert result["shared_product_ids"]==2
    assert result["shared_source_product_groups"]==1
    assert result["within_product_pairs_compared"]==1
    assert result["near_duplicate_pairs_jaccard_ge_0_8"]==1
    assert result["keys_with_label_disagreement"]==0


def test_alternative_classical_protocol():
    from classical_runner import models
    candidates=models()
    for name in ("transformer_classic_logreg","transformer_classic_nb"):
        vec=candidates[name].named_steps["vector"]
        assert vec.max_features==15000 and vec.min_df==5 and vec.max_df==.95
        assert vec.sublinear_tf and vec.ngram_range==(1,2)
    svc=candidates["transformer_classic_svc"]
    assert svc.estimator.named_steps["vector"].max_features==15000
    assert svc.cv==5


def test_private_resume_bundle_roundtrip(tmp_path,monkeypatch):
    import json
    from run_suite import export_bundle,import_bundle,file_sha
    from dataset import EXPECTED_SHA
    monkeypatch.setattr("run_suite.code_revision",lambda:"a"*40)
    root=tmp_path/"run"
    root.mkdir()
    manifest={"source_sha256":EXPECTED_SHA,"data_protocol":"V1","code_revision":"a"*40,"ci_ephemeral":False}
    (root/"manifest.json").write_text(json.dumps(manifest))
    model=root/"tiny"
    (model/"checkpoint-2").mkdir(parents=True)
    (model/"checkpoint-2"/"optimizer.pt").write_bytes(b"fixture")
    (model/"augmentation.csv").write_text("private fixture")
    (root/"merged_sentiment_dataset.csv.gz").write_bytes(b"never export")
    (root/"user_messages.csv").write_text("never export")
    public,public_sha=export_bundle(root,False)
    import zipfile
    with zipfile.ZipFile(public) as z:
        assert "tiny/augmentation.csv" not in z.namelist()
        assert "user_messages.csv" not in z.namelist()
        assert "merged_sentiment_dataset.csv.gz" not in z.namelist()
    with pytest.raises(ValueError,match="non-private"):
        import_bundle(public,public_sha,tmp_path/"bad","a"*40)
    private,digest=export_bundle(root,True)
    with pytest.raises(ValueError,match="SHA-256"):
        import_bundle(private,"0"*64,tmp_path/"bad","a"*40)
    with pytest.raises(ValueError,match="Incompatible"):
        import_bundle(private,digest,tmp_path/"bad","b"*40)
    out=tmp_path/"restored"
    import_bundle(private,digest,out,"a"*40)
    assert (out/"tiny/checkpoint-2/optimizer.pt").read_bytes()==b"fixture"
    assert (out/"tiny/augmentation.csv").read_text()=="private fixture"
    assert not (out/"user_messages.csv").exists()
    assert file_sha(out/"manifest.json")==file_sha(root/"manifest.json")
    with pytest.raises(ValueError,match="empty"):
        import_bundle(private,digest,out,"a"*40)


def test_resume_bundle_rejects_path_traversal(tmp_path):
    import json,zipfile
    from run_suite import import_bundle,file_sha
    from dataset import EXPECTED_SHA
    bundle=tmp_path/"malicious.zip"
    with zipfile.ZipFile(bundle,"w") as z:
        z.writestr("resume_bundle.json",json.dumps({"format_version":1,"private_resume":True,"source_sha256":EXPECTED_SHA,"data_protocol":"V1","code_revision":"a"*40}))
        z.writestr("export_checksums.json","{}")
        z.writestr("../manifest.json","{}")
    with pytest.raises(ValueError,match="Unsafe"):
        import_bundle(bundle,file_sha(bundle),tmp_path/"output","a"*40)
    assert not (tmp_path/"output").exists()


def test_classical_resume_does_not_refit(tmp_path,monkeypatch):
    from classical_runner import run,models
    train=pd.DataFrame({"row_id":range(30),"sentiment":[i%3 for i in range(30)],"text":[("обычный товар описание" if i%3==0 else "отличный товар нравится" if i%3==1 else "плохой товар ужас") for i in range(30)]})
    val=train.iloc[:9].assign(row_id=range(30,39))
    run(train,val,tmp_path,smoke=True,only=["logreg"])
    def fail(*args,**kwargs): raise AssertionError("Unexpected refit")
    from sklearn.linear_model import LogisticRegression
    monkeypatch.setattr(LogisticRegression,"fit",fail)
    run(train,val,tmp_path,smoke=True,only=["logreg"],resume=True)
    (tmp_path/"logreg/model.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="Damaged"):
        run(train,val,tmp_path,smoke=True,only=["logreg"],resume=True)
