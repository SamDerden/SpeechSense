"""Synthetic fixtures only: exercise the guards without authorizing a real experiment."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dataset_v2_loader import MANIFEST_SHA
from research_gate import sha,require_gate
from parameter_report import parameter_report
from neural_runner import average_improving_checkpoints
from final_evaluation import freeze,final_test

def test_gate_rejects_mismatch(tmp_path):
    p=tmp_path/'approval.json'
    p.write_text(json.dumps({'gate':'A','status':'READY','data_protocol':'V2','split_manifest_sha256':MANIFEST_SHA,'code_revision':'a'*40,'approved_by':'synthetic fixture only'}))
    assert require_gate(p,sha(p),'A','a'*40)['status']=='READY'
    with pytest.raises(PermissionError): require_gate(p,'0'*64,'A','a'*40)
    with pytest.raises(PermissionError): require_gate(p,sha(p),'B','a'*40)
    with pytest.raises(PermissionError): require_gate(p,sha(p),'A','b'*40)

def test_parameter_report_actual_freezing():
    model=torch.nn.Module(); model.layers=torch.nn.ModuleList([torch.nn.Linear(2,3),torch.nn.Linear(3,3)])
    for p in model.layers[0].parameters(): p.requires_grad_(False)
    r=parameter_report(model)
    assert r['total_parameters']==21
    assert r['trainable_parameters']==12 and r['frozen_parameters']==9
    assert r['fully_frozen_layers']==1 and r['fully_trainable_layers']==1
    assert r['strategy']=='frozen_backbone_or_partial'

def test_kim_record_checkpoints_average():
    states=[{'weight':torch.tensor([float(i),float(i+2)]),'counter':torch.tensor(i,dtype=torch.long)} for i in range(1,6)]
    avg=average_improving_checkpoints(states)
    torch.testing.assert_close(avg['weight'],torch.tensor([3.,5.]))
    assert avg['counter'].item()==3
    with pytest.raises(ValueError): average_improving_checkpoints([])
    with pytest.raises(ValueError): average_improving_checkpoints(states+states[:1])

def test_frozen_selection_and_single_test(tmp_path,monkeypatch):
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    import joblib
    root=tmp_path; rev='a'*40
    val=pd.DataFrame({'row_id':[1,2,3,4,5,6],'sentiment':[0,1,2,0,1,2],'text':['neutral report','excellent great','terrible bad','neutral information','excellent nice','terrible awful'],'source_dataset':['synthetic']*6})
    test=val.assign(row_id=[7,8,9,10,11,12])
    (root/'manifest.json').write_text(json.dumps({'data_protocol':'V2','experiment_kind':'Full','split_manifest_sha256':MANIFEST_SHA,'code_revision':rev}))
    (root/'suite_status.json').write_text(json.dumps({'fixture':{'status':'PASS'}}))
    candidates=[]
    for name in ['a','b','c']:
        d=root/name; d.mkdir()
        model=Pipeline([('vec',CountVectorizer()),('cls',LogisticRegression(random_state=42))])
        model.fit(val.text,val.sentiment if name in ('a','b') else (val.sentiment+1)%3)
        joblib.dump(model,d/'model.joblib')
        (d/'config.json').write_text(json.dumps({'data_protocol':'V2','split_manifest_sha256':MANIFEST_SHA,'smoke':False}))
        p=model.predict_proba(val.text); f=pd.DataFrame({'row_id':val.row_id,'label':val.sentiment,'prediction':p.argmax(1),'p0':p[:,0],'p1':p[:,1],'p2':p[:,2]})
        f.to_csv(d/'validation_predictions.csv',index=False)
        if name in ('b','c'):
            (d/'best').mkdir()
            (d/'model.joblib').replace(d/'best'/'fixture.joblib')
            (d/'parameter_report.json').write_text('{}')
        candidates.append({'experiment_id':name,'data_protocol':'V2','experiment_kind':'Full'})
    (root/'experiment_matrix.json').write_text(json.dumps(candidates))
    import final_evaluation
    matrix=root/'experiment_matrix.json'
    matrix.write_text(json.dumps(candidates[:1]))
    with pytest.raises(PermissionError,match='single V2 transformer'): freeze(root,val,rev)
    matrix.write_text(json.dumps(candidates))
    decision=freeze(root,val,rev)
    assert decision['winner']=='b' and decision['research_winner']=='a'
    assert decision['winner_kind']=='transformer' and decision['selection_scope']=='single_transformer_only'
    assert [r['experiment_id'] for r in decision['production_ranked']]==['b','c']
    monkeypatch.setattr(final_evaluation,'base_probs',lambda d,frame: joblib.load(d/'best'/'fixture.joblib').predict_proba(frame.text))
    with pytest.raises(FileExistsError): freeze(root,val,rev)
    dsha=sha(root/'frozen_decision.json')
    approval=root/'approval.json'
    approval.write_text(json.dumps({'gate':'B','status':'READY','data_protocol':'V2','split_manifest_sha256':MANIFEST_SHA,'code_revision':rev,'decision_sha256':dsha,'approved_by':'synthetic fixture only'}))
    with pytest.raises(PermissionError): final_test(root,test,rev,approval,sha(approval),'0'*64)
    assert not (root/'final_test').exists()
    metrics=final_test(root,test,rev,approval,sha(approval),dsha)
    assert metrics['model']=='b' and metrics['test_rows']==6
    assert metrics['confusion_matrix_labels']==['Neutral','Positive','Negative']
    with pytest.raises(FileExistsError): final_test(root,test,rev,approval,sha(approval),dsha)
