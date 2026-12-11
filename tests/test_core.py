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
