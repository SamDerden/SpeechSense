"""Isolated SpeechSense serving adapter for measured weighted full-V2 members."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import math
import os
import re
import json

LABELS=('neutral','positive','negative')
MEMBERS=('baseline_tiny','baseline_rubert','baseline_sentiment')
WEIGHTS=(0.1,0.4,0.5)
VERSION='weighted-top3-v2-preliminary-val-08167'
MAX_LENGTH=128
def hexdigest(p):
    from hashlib import file_digest
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def load_config(path, expected):
    if not re.fullmatch(r'[0-9a-f]{64}',expected or ''):
        raise ValueError('missing trusted ensemble checksum')
    p=Path(path)
    if p.is_symlink() or not p.is_file() or not 1<=p.stat().st_size<=32768:
        raise ValueError('invalid ensemble configuration')
    data=p.read_bytes()
    if sha256(data).hexdigest()!=expected:raise ValueError('ensemble checksum mismatch')
    cfg=json.loads(data)
    if cfg.get('version')!=VERSION or cfg.get('labels')!=list(LABELS) or cfg.get('max_length')!=MAX_LENGTH or cfg.get('selection_split')!='validation' or cfg.get('data_protocol')!='V2' or cfg.get('test_used_for_selection') is not False:
        raise ValueError('unexpected ensemble metadata')
    rows=cfg.get('members',[])
    if tuple(row.get('name') for row in rows)!=MEMBERS or tuple(row.get('weight') for row in rows)!=WEIGHTS:
        raise ValueError('unexpected exact members or weights')
    root=p.parent.resolve()
    out=[]
    seen=set()
    for row in rows:
        directory=root/row['name']
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError('invalid member directory')
        manifest=directory/'manifest.json'
        digest=row.get('manifest_sha256','')
        if not re.fullmatch(r'[0-9a-f]{64}',digest) or manifest.is_symlink() or not manifest.is_file() or hexdigest(manifest)!=digest:
            raise ValueError('member manifest checksum mismatch')
        params=json.loads(manifest.read_text())
        relative_files=params.get('files',{})
        expected_weights=row.get('weights_sha256','')
        if not re.fullmatch(r'[0-9a-f]{64}',expected_weights) or expected_weights in seen or relative_files.get('model.safetensors')!=expected_weights:
            raise ValueError('missing or mismatched unique member weights')
        seen.add(expected_weights)
        if params.get('decision_policy',{}).get('thresholds')!=[0,0,0] or params.get('format')!='hf':
            raise ValueError('member policy is not the measured raw probability policy')
        out.append((directory,digest,params['model_version']))
    return out
def weighted(probs):
    rows=tuple(tuple(float(x) for x in row) for row in probs)
    if len(rows)!=3 or any(len(row)!=3 or any(not math.isfinite(x) or not 0<=x<=1 for x in row) or not math.isclose(sum(row),1,abs_tol=1e-5,rel_tol=0) for row in rows):
        raise ValueError('invalid ensemble members probabilities')
    return [math.fsum(w*row[i] for w,row in zip(WEIGHTS,rows)) for i in range(3)]
def load_member(directory):
    import torch
    from transformers import AutoConfig,AutoTokenizer,AutoModelForSequenceClassification
    cfg=AutoConfig.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    if cfg.num_labels!=3 or tuple(cfg.id2label[i].lower() for i in range(3))!=LABELS:
        raise ValueError('member label mismatch')
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(directory,local_files_only=True,trust_remote_code=False,use_safetensors=True).to('cpu').eval()
    def predict(text):
        inputs=tokenizer(text,return_tensors='pt',truncation=True,max_length=MAX_LENGTH)
        with torch.inference_mode():return model(**inputs).logits.float().softmax(-1)[0].tolist()
    return predict
