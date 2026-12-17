"""Versioned non-pickle TF-IDF + binary logistic inference. Verify digest before parsing."""
import hashlib,json,math,re
from pathlib import Path
from stat import S_ISREG
import os
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

MAX_ARTIFACT_BYTES = 30_000_000

def verified_artifact_bytes(path, expected_sha):
    """Read exactly one regular, bounded file; validate digest before decoding."""
    if not re.fullmatch(r'[a-f0-9]{64}', expected_sha or ''):
        raise ValueError('Trusted OOD checksum required')
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Trusted regular OOD artifact required')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_ARTIFACT_BYTES:
            raise ValueError('Trusted bounded OOD artifact required')
        raw = stream.read(MAX_ARTIFACT_BYTES + 1)
    if len(raw) != info.st_size or len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError('OOD artifact size changed')
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('OOD artifact checksum mismatch')
    return raw

def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate OOD artifact key')
        result[key] = value
    return result

def _reject_constant(_):
    raise ValueError('Nonfinite JSON value')

class PortableOOD:
    def __init__(self, data):
        if not isinstance(data,dict) or data.get('format')!='speechsense-ood-logreg-v1' or data.get('classes')!=[0,1] or any(type(c) is not int for c in data['classes']):
            raise ValueError('Invalid OOD format or class order')
        if type(data['threshold']) not in (int,float): raise ValueError('Invalid threshold type')
        self.threshold=float(data['threshold'])
        if not math.isfinite(self.threshold) or not 0<=self.threshold<=1: raise ValueError('Invalid threshold')
        self.policy=data['policy']
        if self.policy not in ('candidate_v2','model_only'): raise ValueError('Invalid policy')
        if type(data.get('production_eligible')) is not bool: raise ValueError('Missing research/production declaration')
        self.production_eligible=data['production_eligible']
        rule_words=data.get('rule_vocabulary',[])
        if not isinstance(rule_words,list) or len(rule_words)>100000 or not all(isinstance(w,str) for w in rule_words): raise ValueError('Invalid rule vocabulary')
        self.vocabulary=frozenset(rule_words)
        if not all(isinstance(w,str) for w in self.vocabulary) or (self.policy=='candidate_v2' and not self.vocabulary): raise ValueError('Invalid rule vocabulary')
        self.vectors=[]; total=0
        if not isinstance(data['features'],list) or not 1<=len(data['features'])<=2: raise ValueError('Invalid feature channels')
        for f in data['features']:
            vocab=f['vocabulary']; n=len(vocab)
            if not isinstance(vocab,dict) or not 0<n<=100000 or set(vocab.values())!=set(range(n)) or not all(isinstance(k,str) and type(v) is int for k,v in vocab.items()):raise ValueError('Invalid vocabulary')
            params=f['params']; analyzer=params['analyzer']; ngrams=params['ngram_range']
            if analyzer not in ('word','char') or not (len(ngrams)==2 and 1<=ngrams[0]<=ngrams[1]<=5) or params['token_pattern'] not in (r'(?u)\b\w\w+\b',r'\S+'):raise ValueError('Unsupported tokenization')
            if params['norm'] not in ('l2','l1',None) or type(params['sublinear_tf']) is not bool or type(params['lowercase']) is not bool:raise ValueError('Invalid TF-IDF options')
            idf=np.asarray(f['idf'],dtype=np.float64)
            if idf.shape!=(n,) or not np.isfinite(idf).all() or (idf<=0).any():raise ValueError('Invalid idf')
            vector=CountVectorizer(vocabulary=vocab,analyzer=analyzer,ngram_range=tuple(ngrams),token_pattern=params['token_pattern'],lowercase=params['lowercase'],dtype=np.float64)
            vector.transform([''])  # Validate and initialize the fixed vocabulary before concurrent inference.
            self.vectors.append((vector,idf,params));total+=n
        self.coef=np.asarray(data['coef'],dtype=np.float64);self.intercept=float(data['intercept'])
        if not self.vectors or self.coef.shape!=(total,) or not np.isfinite(self.coef).all() or not math.isfinite(self.intercept):raise ValueError('Invalid coefficients')
    @classmethod
    def load(cls,path,expected_sha):
        raw=verified_artifact_bytes(path,expected_sha)
        return cls(json.loads(raw,object_pairs_hook=_strict_object,parse_constant=_reject_constant))
    def predict_proba(self,texts):
        matrices=[]
        for vector,idf,params in self.vectors:
            x=vector.transform(texts).tocsr()
            if params['sublinear_tf']:x.data=np.log(x.data)+1
            x.data*=idf[x.indices]
            if params['norm']:x=normalize(x,norm=params['norm'],copy=False)
            matrices.append(x)
        x=matrices[0] if len(matrices)==1 else hstack(matrices,format='csr')
        p=expit(np.asarray(x@self.coef).ravel()+self.intercept)
        if not np.isfinite(p).all():raise ValueError('Nonfinite OOD probabilities')
        return np.column_stack((1-p,p))
    def reason(self,text):
        p=float(self.predict_proba([text])[0,1])
        if self.policy=='model_only':return 'model' if p>self.threshold else None
        try:from .ood_policy_v2 import candidate_reason
        except ImportError:from ood_policy_v2 import candidate_reason
        return candidate_reason(text,p,self.vocabulary,self.threshold)
