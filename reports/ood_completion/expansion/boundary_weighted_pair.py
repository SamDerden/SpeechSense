"""Train an OOD boundary contrast model locally; never open Test, deploy, or publish weights."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
import zipfile

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from . import run_expansion as common
from src.ood_policy_v2 import clean_text
from src.ood_portable import PortableOOD

AUDIT_SHA = '4fac609a792bda750c271a590a0af37a07075bc207139ec359d8e1235052d05a'
STANDALONE_THRESHOLD = .5
GUARDED_OOD_THRESHOLD = .82
STRICT_OOD_THRESHOLD = .95
REQUIRED_FAMILIES = {
    'household_mixed','scheduling','logistics','shop_service','hospitality','transport','query_mixed','anchor_context'
}

# Numeric lexical cues only, not rejection rules. They help a CPU word/char
# model generalize markers of past experience, future logistics and questions.
CUES = {
    'future_time': r'\b(?:завтра|послезавтра|сегодня вечером|позже|через|к вечеру|на утро|в восемь|в пятницу|во вторник|до вечера)\b',
    'planned': r'\b(?:будет|будем|придёт|приедет|начнётся|соберёмся|перенес[её]н[ао]?|назначен[ао]?|жду|закроют|обсудим|заедем)\b',
    'request_verbs': r'\b(?:убери|оставь|поставь|принеси|забери|возьми|закрой|выключи|включи|погаси|передай|скинь|положи|продиктуй|отправь|проверь|захвати|вытри|полей|разрежь|застегни|подтяни|открой|отнеси|принесите|поверни|позови|прими|верни|поправь|уберите|принесите|не забудь|напиши|выясни|найди|расскажи|напомни|куда писать|сообщи|принеси|закинь|прикрой|налей)\b',
    'request_informal': r'\b(?:давай|сможешь|можешь|можно ли|надо|нужно|пора|прошу|пожалуйста|хочу узнать)\b',
    'question_word': r'(?:^|\b)(?:где|когда|сколько|зачем|кто|почему|куда|откуда|который|какое|как|чем|чей|во сколько)(?:\s|$)',
    'experience': r'\b(?:подали|принесли|купил[аи]?|привезли|взвесили|оформили|отправили|доставили|получил[аи]?|проверили|объяснили|заменили|проводили|подош[её]л[аи]?|подошло|держит|работает|заедает|болтал[ао]сь|приш[её]л[аи]?|пришла|разош[её]лся|треснул[аи]?|сломал[аось]*|протекл[ао]|порвал[ао]сь|заикался|помогли|донесли|приняли|прош[её]л[аи]?|подв[её]л[аи]?|совпал[аи]?|хватило|пользуюсь|выдали|упаковали|дождались|ждали)\b',
    'evaluation': r'\b(?:удобн\w*|неудобн\w*|приятн\w*|плох\w*|быстр\w*|медленн\w*|аккуратн\w*|плавн\w*|слом\w*|гряз\w*|мокр\w*|липк\w*|скольз\w*|заеда\w*|порва\w*|протек\w*|вмятин\w*|царапин\w*|болта\w*|нарекани\w*|задержк\w*|нрав\w*|довол\w*)\b',
    'commerce': r'\b(?:товар\w*|доставк\w*|курьер\w*|покупк\w*|магазин\w*|касс\w*|продав\w*|чек\w*|брон\w*|возврат\w*|комплект\w*|сервис\w*|поддержк\w*|перевозчик\w*|примерочн\w*|упаков\w*|скидк\w*|заказ\w*|пересадк\w*|посыл\w*|пример\w*|официант\w*)\b',
    'explicit_eval_subject': r'\b(?:мне|нам|мы|я)\b',
}

class BoundaryFeatures(BaseEstimator, TransformerMixin):
    def fit(self,X,y=None):
        self.regex_={k:re.compile(v,re.I) for k,v in CUES.items()}
        self.vec_=DictVectorizer(dtype=np.float64)
        self.vec_.fit(self.rows(X))
        return self

    def rows(self,texts):
        def one(t):
            out={k:float(bool(p.search(t))) for k,p in self.regex_.items()}
            out['qmark']=float('?' in t)
            out['has_digit']=float(any(c.isdigit() for c in t))
            out['at_most_30']=float(len(t)<=30)
            out['word_count_scaled']=min(len(t.split()),8)/8.
            out['experience_and_object']=out['experience']*out['commerce']
            out['future_and_object']=out['planned']*out['commerce']
            out['question_and_request']=out['question_word']*out['request_verbs']
            return out
        return [one(t) for t in texts]

    def transform(self,X):
        return self.vec_.transform(self.rows(X))

def csv_rows(path, delimiter='\t'):
    with Path(path).open('r',encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f,delimiter=delimiter))

def verify_train_pairs(pairs):
    if not pairs or {p['family'] for p in pairs}!=REQUIRED_FAMILIES:
        raise ValueError('Missing authored training families')
    ids, all_text = set(),set()
    for p in pairs:
        if p['pair_id'] in ids or p['review_tone'] not in ('positive','neutral','negative') or not p['anchor'] or not p['decision_reason']:
            raise ValueError('Invalid pair metadata')
        ids.add(p['pair_id'])
        keys={common.key(clean_text(p[k])) for k in ('review_text','ood_text')}
        if len(keys)!=2 or '' in keys or keys & all_text:
            raise ValueError('Pair members must have unique normalized texts')
        all_text.update(keys)

def make_training(train36, trainshort, weak, legacy):
    short={r.family:r for r in trainshort}
    long_pool={}
    for x in train36:
        if x.family in short and x!=short[x.family]:
            raise ValueError('Conflicting verified review')
        if x.family not in short and len(x.text)>50:
            long_pool.setdefault(x.source,[]).append(x)
    long=[]
    for src,rows in sorted(long_pool.items()):
        selected=sorted(rows,key=lambda x:common.SHA(('boundary-pairs-v2:'+x.family).encode()))
        long.extend(selected[:1200])
    rows=short.values()
    return list(common.dedup(list(rows)+long+weak+legacy).values())

def vectorizer():
    return FeatureUnion([
        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,min_df=2,max_features=27000)),
        ('word',TfidfVectorizer(analyzer='word',ngram_range=(1,2),sublinear_tf=True,min_df=2,max_features=15000,token_pattern=r'(?u)\b\w+\b')),
        ('lexical',BoundaryFeatures()),
    ],transformer_weights={'char':1.,'word':1.,'lexical':.6})

def fit(base, pairs, boundary_weights=None):
    t0=time.monotonic()
    tx=[clean_text(x.text) for x in base]
    y=np.array([x.label for x in base],dtype=int)
    weights=np.array([.65 if x.source=='massive_ru_train_weak_ood' else (1.45 if x.label==0 and len(x.text)<=30 else 1.) for x in base])
    if boundary_weights is not None:
        weights *= boundary_weights
    if pairs:
        tx.extend(clean_text(row[key]) for row in pairs for key in ('review_text','ood_text'))
        y=np.r_[y, np.tile((0,1),len(pairs))]
        weights=np.r_[weights,np.full(2*len(pairs),6.)]
    v=vectorizer()
    X=v.fit_transform(tx).tocsr()
    if pairs:
        differences = X[len(base)+1::2] - X[len(base)::2]
        X=sparse.vstack([X,differences,-differences], format='csr')
        y=np.r_[y,np.ones(len(pairs),dtype=int),np.zeros(len(pairs),dtype=int)]
        weights=np.r_[weights,np.full(2*len(pairs),4.)]
    m=LogisticRegression(C=2,solver='liblinear',max_iter=400,class_weight='balanced',random_state=20261219)
    m.fit(X,y,sample_weight=weights)
    # SHA fixes learned weights, vectorizers and feature order without sharing vocabularies.
    h=sha256()
    for _, part in v.transformer_list:
        vocab=part.vec_.vocabulary_ if isinstance(part,BoundaryFeatures) else part.vocabulary_
        h.update(json.dumps({k:int(i) for k,i in vocab.items()},sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
        if hasattr(part,'idf_'):
            h.update(part.idf_.astype('<f8').tobytes())
    for z in (m.coef_,m.intercept_):
        h.update(z.astype('<f8').tobytes())
    return v,m,h.hexdigest(),round(time.monotonic()-t0,3)

def pred(thing,texts):
    v,m,*_=thing
    return np.concatenate([m.predict_proba(v.transform(texts[i:i+768]))[:,1] for i in range(0,len(texts),768)])

def decisions(c8,p,bound):
    if bound is None:
        return p, p>STANDALONE_THRESHOLD
    score=np.where(p>=bound,1.,c8)
    return score, (c8>.2750000000000001)|(p>=bound)

def overlap_indices(audit_rows,fit_rows,aug):
    anchors={common.key(r['anchor']) for r in aug}
    keys={common.key(clean_text(r.text)) for r in fit_rows}
    for r in aug:
        keys.update(common.key(clean_text(r[k])) for k in ('review_text','ood_text'))
    length_buckets={}
    for k in keys:
        length_buckets.setdefault(len(k),[]).append(k)
    def near(a):
        if not a:
            return False
        for n,bucket in length_buckets.items():
            if min(n,len(a))/max(n,len(a))<.86:
                continue
            ag={a[i:i+3] for i in range(len(a)-2)}
            for q in bucket:
                if len(a)<8 or not ag & {q[i:i+3] for i in range(len(q)-2)}:
                    continue
                if SequenceMatcher(None,a,q,autojunk=False).ratio()>=.88:
                    return True
        return False
    retained,dropped=[],Counter()
    for row in audit_rows:
        a=common.key(row['anchor'])
        rk,ok=[common.key(clean_text(row[k])) for k in ('review','everyday')]
        if len(a)>=4 and any(min(len(a),len(z))/max(len(a),len(z))>=.88 and SequenceMatcher(None,a,z,autojunk=False).ratio()>=.9 for z in anchors):
            dropped['shared_anchor']+=1
        elif rk in keys or ok in keys:
            dropped['exact_text']+=1
        elif near(rk) or near(ok):
            dropped['near_text']+=1
        else:
            retained.append(row)
    return retained,dict(dropped)

def main(a):
    for path,sha in ((a.natural,common.NATURAL_SHA),(a.manifest,common.MANIFEST_SHA),
                     (a.v2,common.DATA_SHA),(a.short_v2,common.SHORT_SHA),(a.prior,common.PRIOR_SHA)):
        common.verified(path,sha)
    with a.manifest.open('r',encoding='utf-8',newline='') as f:
        manifest={r['row_id']:(r['split'],r['sentiment'],r['group_id']) for r in csv.DictReader(f)
                  if r['split'] in ('train','validation')}
    v2=common.sentiment_rows(a.v2,manifest)
    short=common.sentiment_rows(a.short_v2,manifest,3274,0,50)['train']
    with zipfile.ZipFile(a.natural) as natural,zipfile.ZipFile(a.prior) as prior:
        raw = natural.read('experiment/candidate_private.json')
        if common.SHA(raw)!=common.C8_SHA:
            raise ValueError('Unexpected frozen C8')
        c8=PortableOOD(json.loads(raw))
        weak=common.massive_train(a.massive,natural)
        _, pubdev=common.public_development(natural)
        eligible_old,olddev=common.original_rows(prior,manifest)

    pairs=csv_rows(a.pairs)
    verify_train_pairs(pairs)
    legacy_ood=[r for r in eligible_old if r.label==1]
    forbidden={common.key(x.text) for x in olddev+pubdev+v2['validation']}
    base=[r for r in make_training(v2['train'],short,weak,legacy_ood) if common.key(r.text) not in forbidden]
    base_review_count=sum(r.label==0 for r in base)
    originals=common.dedup(base)
    usable=[]
    for p in pairs:
        review,ood=[common.key(clean_text(p[k])) for k in ('review_text','ood_text')]
        if review in forbidden or ood in forbidden:
            continue
        if review in originals or ood in originals:
            continue
        usable.append(p)
    if len(usable)<80:
        raise ValueError('Too many pair overlaps, do not refit after examining data')
    before=fit(base,[])
    after=fit(base,usable)
    freeze = {
       'threshold_standalone':STANDALONE_THRESHOLD,'threshold_overlay':GUARDED_OOD_THRESHOLD,
       'threshold_strict_overlay':STRICT_OOD_THRESHOLD,'base_c8':common.C8_SHA,
       'without_pairs':before[2],'with_pairs':after[2],'pair_dataset_sha':common.SHA(Path(a.pairs).read_bytes()),
       'n_train_base':len(base),'n_train_pairs':len(usable),'n_train_base_reviews':base_review_count,
    }
    print('FREEZE '+json.dumps(freeze),file=sys.stderr,flush=True)
    # Only now read the separately authored audit. No labels/text from it influenced fitting or thresholds.
    common.verified(a.eval,AUDIT_SHA)
    audit=csv_rows(a.eval)
    retained,drops=overlap_indices(audit,base,usable)
    if len(audit)!=60 or len(retained)<25:
        raise ValueError('Independent pair audit did not reach minimum retained coverage')
    report={'freeze':freeze,'provenance':'authored_synthetic_pairs_plus_existing_approved_train',
            'base_train_sources':dict(Counter(r.source for r in base)),
            'pair_training_families':dict(Counter(r['family'] for r in usable)),
            'pair_training_review_tone':dict(Counter(r['review_tone'] for r in usable)),
            'authored_pairs_raw':len(pairs),'authored_review_short_n':sum(len(clean_text(p['review_text']))<=30 for p in pairs),
            'authored_ood_short_n':sum(len(clean_text(p['ood_text']))<=30 for p in pairs),
            'audit_original_pairs':len(audit),'audit_retained_pairs':len(retained),'audit_drops':drops,
            'audit_original_families':len({r['family'] for r in audit}),'audit_retained_families':len({r['family'] for r in retained}),
            'fit_seconds':{'without_pairs':before[3],'with_pairs':after[3]}, 'comparisons':{},
            'production_eligible':False}
    v2val=v2['validation']
    strictshort=sum(len(r.text)<=30 for r in v2val)
    if strictshort!=252:
        raise ValueError('The short V2 Validation slice does not match the baseline')
    matched=list(common.dedup(olddev+pubdev).values())
    aset=[common.Case(clean_text(r[k]),i,r['family'],'independent_authored_synthetic') for r in retained
          for i,k in enumerate(('review','everyday'))]
    for name,rows in [('independent_authored_pairs',aset),('legacy_development',matched),('v2_validation',v2val)]:
        ts=[clean_text(r.text) for r in rows]
        c=np.concatenate([c8.predict_proba(ts[i:i+768])[:,1] for i in range(0,len(ts),768)])
        a0=pred(before,ts)
        a1=pred(after,ts)
        y=np.array([r.label for r in rows])
        sh=np.array([len(t)<=30 for t in ts])
        specs={'char_C8':(c,c>c8.threshold),'no_pairs_standalone':decisions(c,a0,None),
               'with_pairs_standalone':decisions(c,a1,None),
               'no_pairs_overlay':decisions(c,a0,GUARDED_OOD_THRESHOLD),
               'with_pairs_overlay':decisions(c,a1,GUARDED_OOD_THRESHOLD),
               'with_pairs_strict_overlay':decisions(c,a1,STRICT_OOD_THRESHOLD)}
        report['comparisons'][name]={}
        for k,(p,d) in specs.items():
            m=common.stat(y,p,d)
            m.update(short_id_n=int(((y==0)&sh).sum()),short_id_accepted=int(((y==0)&sh&~d).sum()))
            if name=='independent_authored_pairs':
                m['pairs_both_correct']=int(((~d[::2])&d[1::2]).sum())
                m['within_pair_correct_ranking']=int((p[1::2]>p[::2]).sum())
                m['family_pairs_correct']={f:int(sum((not d[2*i]) and d[2*i+1] for i,row in enumerate(retained) if row['family']==f))
                                           for f in sorted({r['family'] for r in retained})}
            report['comparisons'][name][k]=m
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','natural','manifest','v2','short-v2','massive','pairs','eval'):
        p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
