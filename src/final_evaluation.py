"""Validation-only winner selection and a one-time, guarded final evaluation."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import evaluate
from transformer_ensemble import predict, load_predictions
from dataset_v2_loader import MANIFEST_SHA
from research_gate import sha, require_gate

COLS=['p0','p1','p2']
LABELS=['Neutral','Positive','Negative']

def atomic_json(path,value):
    path=Path(path); tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)); tmp.replace(path)

def safe(root, rel):
    root=Path(root).resolve(); p=root/rel
    if p.is_symlink() or not p.resolve().is_relative_to(root): raise ValueError('Unsafe artifact path')
    return p

def read_prediction(path, expected):
    ref,stack=load_predictions([path],expected)
    f=pd.read_csv(path).sort_values('row_id').reset_index(drop=True)
    return ref,stack[0],f.prediction.to_numpy()

def model_kind(d):
    if (d/'decision_policy.json').is_file(): return 'ensemble'
    if (d/'model.joblib').is_file(): return 'sklearn'
    if (d/'model.bin').is_file(): return 'fasttext'
    if (d/'best.pt').is_file(): return 'neural'
    if (d/'best').is_dir(): return 'transformer'
    raise ValueError('No supported model artifact: '+str(d))

def model_artifacts(root, rel, visited=None):
    visited=set() if visited is None else visited
    if rel in visited: raise ValueError('Recursive ensemble')
    visited=visited|{rel}; d=safe(root,rel); kind=model_kind(d)
    if kind=='ensemble':
        paths=[d/'decision_policy.json']
        policy=json.loads(paths[0].read_text())
        if policy.get('selection_split')!='validation' or not policy.get('members'): raise ValueError('Invalid ensemble policy')
        for member in policy['members']: paths.extend(model_artifacts(root,member,visited))
    else:
        config=json.loads((d/'config.json').read_text())
        if config.get('data_protocol')!='V2' or config.get('split_manifest_sha256')!=MANIFEST_SHA or config.get('smoke') is not False:
            raise ValueError('Not a full V2 model: '+rel)
        paths=[d/'config.json']
        if kind=='sklearn': paths.append(d/'model.joblib')
        if kind=='fasttext': paths.append(d/'model.bin')
        if kind=='neural': paths.extend([d/'best.pt',d/'vocab.json'])
        if kind=='transformer':
            paths.extend(p for p in (d/'best').rglob('*') if p.is_file())
            paths.append(d/'parameter_report.json')
    if not all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path(root).resolve()) for p in paths):
        raise ValueError('Missing or unsafe model artifact: '+rel)
    return paths

def validation_policy(root, rel, expected):
    d=safe(root,rel); ref,p,yhat=read_prediction(d/'validation_predictions.csv',expected)
    kind=model_kind(d)
    if kind=='ensemble':
        policy=json.loads((d/'decision_policy.json').read_text())
        members=policy['members']; w=np.asarray(policy['weights'],dtype=float)
        if w.shape!=(len(members),) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):
            raise ValueError('Invalid ensemble weights')
        if len(set(members))!=len(members) or any(model_kind(safe(root,m))=='ensemble' for m in members):
            raise ValueError('Only unique base model members supported')
        stack=np.stack([read_prediction(safe(root,m)/'validation_predictions.csv',expected)[1] for m in members])
        np.testing.assert_allclose(p,np.tensordot(w,stack,axes=1),rtol=1e-6,atol=1e-8)
        np.testing.assert_array_equal(yhat,predict(p,policy['thresholds']))
    else:
        np.testing.assert_array_equal(yhat,p.argmax(1))
    return evaluate(ref.label.to_numpy(),p,yhat)

def full_manifest(root):
    root=Path(root); m=json.loads((root/'manifest.json').read_text())
    if m.get('data_protocol')!='V2' or m.get('experiment_kind')!='Full' or m.get('split_manifest_sha256')!=MANIFEST_SHA:
        raise PermissionError('Full V2 manifest required')
    return m

def freeze(root,val,revision):
    root=Path(root).resolve(); m=full_manifest(root)
    if m.get('code_revision')!=revision: raise ValueError('Code revision mismatch')
    dest=root/'frozen_decision.json'
    if dest.exists(): raise FileExistsError('Decision already frozen; do not overwrite')
    statuses=json.loads((root/'suite_status.json').read_text())
    if not statuses or any(v.get('status')!='PASS' for v in statuses.values()):
        raise PermissionError('Incomplete training suite')
    expected=val[['row_id','sentiment']].rename(columns={'sentiment':'label'})
    # Registry of completed candidate paths, produced by FULL; no discovery from Test.
    registry=json.loads((root/'experiment_matrix.json').read_text())
    if not registry or len({r['experiment_id'] for r in registry})!=len(registry): raise ValueError('Missing or duplicate experiment registry')
    ranked=[]
    for row in registry:
        rel=row['experiment_id']
        if row.get('experiment_kind')!='Full' or row.get('data_protocol')!='V2': raise ValueError('Mixed protocol or smoke registry')
        model_artifacts(root,rel)
        metric=validation_policy(root,rel,expected)
        kind=model_kind(safe(root,rel))
        ranked.append({'experiment_id':rel,'macro_f1':metric['macro_f1'],'accuracy':metric['accuracy'],'model_kind':kind,'production_eligible':kind=='transformer'})
    ranked.sort(key=lambda x:(-x['macro_f1'],x['experiment_id']))
    eligible=[r for r in ranked if r['production_eligible']]
    if not eligible: raise PermissionError('A completed single V2 transformer is required for production selection')
    winner=eligible[0]['experiment_id']
    files=model_artifacts(root,winner)
    frozen={'data_protocol':'V2','split_manifest_sha256':MANIFEST_SHA,'code_revision':revision,'selection_split':'validation','primary_metric':'macro_f1','tie_breaker':'experiment_id ascending','winner':winner,'winner_kind':model_kind(root/winner),'selection_scope':'single_transformer_only','research_winner':ranked[0]['experiment_id'],'production_ranked':eligible,'ranked':ranked,'validation_rows':len(val),'winner_artifact_sha256':{p.relative_to(root).as_posix():sha(p) for p in files},'manifest_sha256':sha(root/'manifest.json'),'registry_sha256':sha(root/'experiment_matrix.json')}
    atomic_json(dest,frozen); print('FROZEN_DECISION_SHA256',sha(dest),flush=True)
    return frozen

def base_probs(d,frame):
    kind=model_kind(d); cfg=json.loads((d/'config.json').read_text())
    if kind=='sklearn':
        import joblib
        model=joblib.load(d/'model.joblib')
        return model.predict_proba(frame.text)[:,[list(model.classes_).index(k) for k in (0,1,2)]]
    if kind=='fasttext':
        import fasttext
        model=fasttext.load_model(str(d/'model.bin')); labels,values=model.predict(frame.text.tolist(),k=3)
        p=np.zeros((len(frame),3),dtype=float)
        for i,(ls,ps) in enumerate(zip(labels,values)):
            for label,v in zip(ls,ps): p[i,int(label.removeprefix('__label__'))]=v
        if not np.allclose(p.sum(1),1,atol=5e-5,rtol=0): raise ValueError('Invalid FastText probabilities')
        return p/p.sum(1,keepdims=True)
    import torch
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if kind=='neural':
        from neural_runner import TextCNN,BiLSTM,KimCNNv4,encode,infer,tokens
        from torch.utils.data import DataLoader
        vocab=json.loads((d/'vocab.json').read_text()); dim=cfg['embedding_dim']; arch=cfg['architecture']; drop=cfg['dropout']
        model=TextCNN(len(vocab),embedding_dim=dim,dropout=drop) if arch=='cnn' else BiLSTM(len(vocab),dim,drop,'last' if cfg['experiment']=='bilstm_fasttext_last' else 'mean') if arch=='bilstm' else KimCNNv4(len(vocab),dim)
        state=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
        if state['config']!=cfg: raise ValueError('Neural checkpoint configuration mismatch')
        model.load_state_dict(state['model']); model.to(device)
        if cfg['experiment']=='textcnn_lemma_aug':
            import pymorphy3
            from functools import lru_cache
            morph=pymorphy3.MorphAnalyzer()
            @lru_cache(maxsize=100000)
            def lemma(w): return morph.parse(w)[0].normal_form if re.fullmatch(r'[а-яё]+',w) else w
            frame=frame.assign(text=frame.text.map(lambda t:' '.join(lemma(w) for w in tokens(t))))
        return infer(model,DataLoader(encode(frame,vocab,cfg['max_len']),batch_size=min(64,cfg['batch']),shuffle=False),device)
    if kind=='transformer':
        from transformers import AutoTokenizer
        from transformer_heads import load_model
        tok=AutoTokenizer.from_pretrained(d/'best'); model=load_model(d/'best').to(device).eval()
        out=[]; batch=max(1,min(4,int(cfg['batch'])))
        with torch.no_grad():
            for i in range(0,len(frame),batch):
                data=tok(frame.text.iloc[i:i+batch].tolist(),truncation=True,max_length=cfg['max_length'],padding=True,return_tensors='pt')
                logits=model(**{k:v.to(device) for k,v in data.items()}).logits
                out.append(logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(out)
    raise ValueError('Unsupported base model kind')

def infer_winner(root,rel,frame):
    d=safe(root,rel)
    if model_kind(d)!='ensemble':
        p=base_probs(d,frame); return p,p.argmax(1)
    policy=json.loads((d/'decision_policy.json').read_text())
    p=np.tensordot(np.asarray(policy['weights']),np.stack([base_probs(safe(root,m),frame) for m in policy['members']]),axes=1)
    return p,predict(p,policy['thresholds'])

def error_analysis(frame,p,pred):
    report=frame[['row_id','text','sentiment','source_dataset']].copy()
    report['prediction']=pred; report['confidence']=p.max(1); report['length']=report.text.str.len()
    report['length_bin']=pd.cut(report.length,[0,100,300,1000,10000,float('inf')],include_lowest=True)
    report['wrong']=report.sentiment.ne(report.prediction)
    summary={}
    for col in ('sentiment','source_dataset','length_bin'):
        summary[col]=[{'group':str(k),'rows':len(g),'errors':int(g.wrong.sum()),'error_rate':float(g.wrong.mean())} for k,g in report.groupby(col,observed=True)]
    examples=[]
    for (truth,guess),g in report[report.wrong].groupby(['sentiment','prediction']):
        for r in g.sort_values(['confidence','row_id'],ascending=[False,True]).head(3).itertuples():
            text=r.text
            if re.search(r'\b(но|однако|хотя|зато)\b',text.casefold()): cause='Возможна смешанная тональность или контраст частей текста'
            elif re.search(r'\b(не|нет|ни|без)\b',text.casefold()): cause='Возможно неверно учтены отрицание или контекст'
            elif r.length<100: cause='Возможно недостаточно контекста в коротком тексте'
            else: cause='Требуется ручная проверка контекста и корректности метки'
            examples.append({'row_id':int(r.row_id),'text':text,'true_class':LABELS[int(truth)],'prediction':LABELS[int(guess)],'confidence':float(r.confidence),'source':r.source_dataset,'possible_cause':cause,'cause_status':'hypothesis_not_manually_verified'})
    return {'slices':summary,'error_examples':examples,'warning':'Причины ошибок являются гипотезами; примеры и исходный текст хранятся приватно.'}

def final_test(root,test,revision,approval,digest,decision_sha):
    root=Path(root).resolve(); m=full_manifest(root); decision=root/'frozen_decision.json'
    if not decision_sha or sha(decision)!=decision_sha: raise PermissionError('Trusted frozen decision SHA-256 required')
    require_gate(approval,digest,'B',revision,decision_sha)
    f=json.loads(decision.read_text())
    if f.get('code_revision')!=revision or f.get('selection_split')!='validation' or f.get('split_manifest_sha256')!=MANIFEST_SHA or f.get('manifest_sha256')!=sha(root/'manifest.json') or f.get('registry_sha256')!=sha(root/'experiment_matrix.json'):
        raise ValueError('Frozen decision or provenance mismatch')
    if f.get('selection_scope')!='single_transformer_only' or f.get('winner_kind')!='transformer' or model_kind(safe(root,f['winner']))!='transformer':
        raise PermissionError('Final production evaluation requires one frozen transformer, not a research ensemble')
    actual={p.relative_to(root).as_posix():sha(p) for p in model_artifacts(root,f['winner'])}
    if actual!=f['winner_artifact_sha256']: raise ValueError('Frozen model artifact mismatch')
    out=root/'final_test'; out.mkdir(exist_ok=False)
    atomic_json(out/'evaluation_lock.json',{'decision_sha256':decision_sha,'status':'STARTED','winner':f['winner']})
    p,pred=infer_winner(root,f['winner'],test)
    metrics=evaluate(test.sentiment.to_numpy(),p,pred)
    metrics.update(data_protocol='V2',decision_sha256=decision_sha,model=f['winner'],test_rows=len(test))
    frame=pd.DataFrame({'row_id':test.row_id,'label':test.sentiment,'prediction':pred,'p0':p[:,0],'p1':p[:,1],'p2':p[:,2]})
    frame.to_csv(out/'test_predictions.csv',index=False)
    atomic_json(out/'test_metrics.json',metrics)
    atomic_json(out/'error_analysis.json',error_analysis(test,p,pred))
    atomic_json(out/'evaluation_lock.json',{'decision_sha256':decision_sha,'status':'COMPLETE','winner':f['winner'],'metrics_sha256':sha(out/'test_metrics.json')})
    print('FINAL_TEST_COMPLETE',f['winner'],flush=True)
    return metrics
