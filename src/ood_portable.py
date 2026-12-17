"""Versioned non-pickle TF-IDF + binary logistic inference. Verify digest before parsing."""
import hashlib,json,math,re
from pathlib import Path
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

class PortableOOD:
    def __init__(self, data):
        if data.get('format')!='speechsense-ood-logreg-v1' or data.get('classes')!=[0,1]:
            raise ValueError('Invalid OOD format or class order')
        self.threshold=float(data['threshold'])
        if not math.isfinite(self.threshold) or not 0<=self.threshold<=1: raise ValueError('Invalid threshold')
        self.policy=data['policy']
        if self.policy not in ('candidate_v2','model_only'): raise ValueError('Invalid policy')
        if type(data.get('production_eligible')) is not bool: raise ValueError('Missing research/production declaration')
        self.production_eligible=data['production_eligible']
        self.vocabulary=frozenset(data.get('rule_vocabulary',[]))
        if not all(isinstance(w,str) for w in self.vocabulary) or (self.policy=='candidate_v2' and not self.vocabulary): raise ValueError('Invalid rule vocabulary')
        self.vectors=[]; total=0
        for f in data['features']:
            vocab=f['vocabulary']; n=len(vocab)
            if not isinstance(vocab,dict) or not 0<n<=100000 or set(vocab.values())!=set(range(n)) or not all(isinstance(k,str) and type(v) is int for k,v in vocab.items()):raise ValueError('Invalid vocabulary')
            params=f['params']; analyzer=params['analyzer']; ngrams=params['ngram_range']
            if analyzer not in ('word','char') or not (len(ngrams)==2 and 1<=ngrams[0]<=ngrams[1]<=5) or params['token_pattern'] not in (r'(?u)\b\w\w+\b',r'\S+'):raise ValueError('Unsupported tokenization')
            if params['norm'] not in ('l2','l1',None) or type(params['sublinear_tf']) is not bool or type(params['lowercase']) is not bool:raise ValueError('Invalid TF-IDF options')
            idf=np.asarray(f['idf'],dtype=np.float64)
            if idf.shape!=(n,) or not np.isfinite(idf).all() or (idf<=0).any():raise ValueError('Invalid idf')
            vector=CountVectorizer(vocabulary=vocab,analyzer=analyzer,ngram_range=tuple(ngrams),token_pattern=params['token_pattern'],lowercase=params['lowercase'],dtype=np.float64)
            self.vectors.append((vector,idf,params));total+=n
        self.coef=np.asarray(data['coef'],dtype=np.float64);self.intercept=float(data['intercept'])
        if not self.vectors or self.coef.shape!=(total,) or not np.isfinite(self.coef).all() or not math.isfinite(self.intercept):raise ValueError('Invalid coefficients')
    @classmethod
    def load(cls,path,expected_sha):
        path=Path(path)
        if not re.fullmatch(r'[a-f0-9]{64}',expected_sha or '') or not path.is_file() or path.is_symlink() or path.stat().st_size>30_000_000:raise ValueError('Trusted bounded OOD artifact required')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('OOD artifact checksum mismatch')
        return cls(json.loads(raw))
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
