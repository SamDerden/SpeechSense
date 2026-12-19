"""Short-review OOD rescue study. Thresholds fitted on Train-derived development only."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from . import run_expansion as common
from . import boundary_weighted_pair as paired
from src.ood_portable import PortableOOD

FULL_DATA_SHA='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae'
AUDIT='a1cc346039fec8d38f118fdcef809f893625c36a7d07cf78eed122328384926e'
SALT='short-rescue-dev-2026-12-19-v1:'

def cal_group(group):
    return int(common.SHA((SALT+group).encode())[:8],16)%4==0

def split_rows(rows,review_blocks):
    """Keep approved V2 groups and upstream MASSIVE groups disjoint."""
    tr,va=[],[]
    for r in rows:
        rid=r.family.removeprefix('v2:')
        group=('v2:'+review_blocks[rid]) if r.source.startswith('v2:train:') else r.family
        (va if cal_group(group) else tr).append(r)
    return tr,va

def preds(c8,m,rows):
    t=[r.text for r in rows]
    if not t:
        raise ValueError('Empty scoring set')
    base=np.concatenate([c8.predict_proba(t[i:i+768])[:,1] for i in range(0,len(t),768)])
    new=np.column_stack([paired.pred(one,t) for one in m])
    return base,new,np.array([r.label for r in rows]),np.array([len(r.text)<=30 for r in rows])

def apply(b,q,sh,th,rescue,cap,guard):
    old=b>th
    if rescue is not None:
        rescue_mask=old&sh&(b<=cap)&(q[:,0]<=rescue)
    else:
        rescue_mask=np.zeros(len(q),dtype=bool)
    guard_mask=(~old)&sh&(q[:,1]>=guard) if guard is not None else np.zeros(len(q),dtype=bool)
    d=(old & ~rescue_mask)|guard_mask
    return d,rescue_mask,guard_mask

def calibrate(b,q,y,sh,th):
    """Choose one rule without allowing any new error to mask a repaired one."""
    old=b>th
    neg=(y==1)
    if int((sh & neg).sum())<70 or int((sh & ~neg).sum())<100:
        raise ValueError('Short Train calibration coverage too low')
    params=[]
    for r in (None,.015,.025,.04,.06,.10,.15,.22,.35,.50):
        for cap in (.42,.55,.72,1.0):
            for g in (None,.70,.78,.85,.90,.94,.97,.99,.995):
                d,rm,gm=apply(b,q,sh,th,r,cap,g)
                # No added OOD passthroughs or misplaced review rejections in Train calibration.
                if (rm&neg).any() or (gm&~neg).any():
                    continue
                saved=int((rm&~neg).sum());caught=int((gm&neg).sum())
                key=(saved,caught,-int(r is not None),-int(g is not None),-(r or 0),g or 1.1,-cap)
                params.append((key,r,cap,g))
    key,r,cap,g=max(params,key=lambda a:a[0])
    return {'rescue_p_ood_lte':r,'c8_rescue_ceiling':cap,'guard_p_ood_gte':g,
            'cal_saved_reviews':key[0],'cal_additional_ood_blocked':key[1]}

def describe(b,q,y,sh,c8th,config):
    old=b>c8th
    d,rm,gm=apply(b,q,sh,c8th,config['rescue_p_ood_lte'],config['c8_rescue_ceiling'],config['guard_p_ood_gte'])
    neutral=lambda pred:int((sh&(y==0)&~pred).sum())
    m=lambda pred:np.array([[int(((y==i)&(pred==j)).sum()) for j in (0,1)] for i in (0,1)]).tolist()
    return {'n':len(y),'short_review_n':int((sh&(y==0)).sum()),
            'short_base_retained':neutral(old),'short_candidate_retained':neutral(d),
            'short_ood_n':int((sh&(y==1)).sum()),'base_confusion':m(old),'candidate_confusion':m(d),
            'changed':{'rescued_reviews':int((rm&(y==0)).sum()),'new_ood_passthroughs':int((rm&(y==1)).sum()),
                       'new_reviews_rejected':int((gm&(y==0)).sum()),'new_ood_rejected':int((gm&(y==1)).sum())}}

def bounded_v2(path, manifest):
    """Use only allowlisted CSV records; skip all other records before UTF-8/CSV parsing.

    The frozen RFC4180 CSV uses doubled quotes; parity groups physical lines
    without inspecting any skipped row's fields. The checksum pins this representation.
    """
    common.verified(path,FULL_DATA_SHA)
    csv.field_size_limit(10_000_000)
    by_label={}
    for rid,(split,label,grp) in manifest.items():
        if split=='train':
            by_label.setdefault(label,[]).append(rid)
    long_ids=set()
    for label,rows in sorted(by_label.items()):
        selected=sorted(rows,key=lambda rid:common.SHA(('short-rescue-long-v1:'+rid).encode()))[:12000]
        if len(selected)!=12000:
            raise ValueError('Insufficient frozen Train members')
        long_ids.update(selected)
    result={'train':[],'validation':[]}
    short=[]
    with gzip.open(path,'rb') as f:
        hdr=next(csv.reader([f.readline().decode('utf-8')],strict=True))
        ti,yi=[hdr.index(name) for name in ('text','sentiment')]
        ix=0
        quoted=False
        batch=[]
        for raw in f:
            rid=str(ix)
            selected=manifest.get(rid)
            if selected is not None:
                batch.append(raw)
            quoted ^= bool(raw.count(b'"')%2)
            if quoted:
                continue
            if selected is not None:
                split,label,_=selected
                parser=csv.reader(io.StringIO(b''.join(batch).decode('utf-8'),newline=''),strict=True)
                values=next(parser)
                if len(values)!=len(hdr) or next(parser,None) is not None or values[yi]!=label:
                    raise ValueError('Input record mismatches the frozen manifest')
                t=paired.clean_text(values[ti])
                row=common.Case(t,0,'v2:'+rid,f'v2:{split}:{label}')
                if split=='validation' or rid in long_ids:
                    result[split].append(row)
                if split=='train' and t and len(t)<=50:
                    short.append(row)
                batch.clear()
            ix+=1
        if quoted or batch:
            raise ValueError('Incomplete frozen CSV row')
    if len(result['train'])!=36000 or len(result['validation'])!=33599 or len(short)!=3274:
        raise ValueError('Unexpected frozen Train/Validation footprints')
    return result,short

def main(a):
    for path,sha in ((a.natural,common.NATURAL_SHA),(a.manifest,common.MANIFEST_SHA),
                     (a.prior,common.PRIOR_SHA)):
        common.verified(path,sha)
    with a.manifest.open('r',encoding='utf-8',newline='') as f:
        manifest={r['row_id']:(r['split'],r['sentiment'],r['group_id']) for r in csv.DictReader(f)
                  if r['split'] in ('train','validation')}
    if a.full_v2:
        v2,short=bounded_v2(a.full_v2,manifest)
    else:
        if a.v2 is None or a.short_v2 is None:
            raise ValueError('Provide the full archive or both allowlisted exports')
        common.verified(a.v2,common.DATA_SHA)
        common.verified(a.short_v2,common.SHORT_SHA)
        v2=common.sentiment_rows(a.v2,manifest)
        short=common.sentiment_rows(a.short_v2,manifest,3274,0,50)['train']
    with zipfile.ZipFile(a.natural) as natural,zipfile.ZipFile(a.prior) as prior:
        raw = natural.read('experiment/candidate_private.json')
        if common.SHA(raw)!=common.C8_SHA:
            raise ValueError('Unexpected frozen C8')
        c8=PortableOOD(json.loads(raw))
        weak=common.massive_train(a.massive,natural)
        _, pubdev=common.public_development(natural)
        old_train,olddev=common.original_rows(prior,manifest)

    p=paired.csv_rows(a.pairs)
    paired.verify_train_pairs(p)
    excluded={common.key(x.text) for x in olddev+pubdev+v2['validation']}
    rows=paired.make_training(v2['train'],short,weak,[x for x in old_train if x.label==1])
    rows=[x for x in rows if common.key(x.text) not in excluded]
    groups={rid:m[2] for rid,m in manifest.items() if m[0]=='train'}
    tr,cal=split_rows(rows,groups)
    cal_text={common.key(x.text) for x in cal}
    train_text={common.key(x.text) for x in tr}
    usable=[z for z in p if all(common.key(z[k]) not in (cal_text|train_text|excluded)
                                for k in ('review_text','ood_text'))]
    if len(usable)<80:
        raise ValueError('Pair leakage filter retained too few cases')
    c8_train=np.concatenate([c8.predict_proba([x.text for x in tr[i:i+768]])[:,1] for i in range(0,len(tr),768)])
    # Rescue model learns only short, otherwise-rejected examples;
    # the veto uses separately learned features/weights on the broad Train pool.
    hard=[i for i,x in enumerate(tr) if len(x.text)<=30]
    rescue_train=[tr[i] for i in hard]
    rescue_weights=np.array([9. if c8_train[i]>c8.threshold else .35 for i in hard])
    m=(paired.fit(rescue_train,usable,rescue_weights),paired.fit(tr,usable))
    base_probs,candidate_probs,y,sh=preds(c8,m,cal)
    config=calibrate(base_probs,candidate_probs,y,sh,c8.threshold)
    freeze={'config':config,'residual_model_sha':[one[2] for one in m],'baseline_sha':common.C8_SHA,'threshold':c8.threshold,
            'n_train_base':len(tr),'train_by_source':dict(Counter(x.source for x in tr)),
            'n_calibration_train_derived':len(cal),'cal_by_source':dict(Counter(x.source for x in cal)),
            'n_authored_train_pairs':len(usable),'authored_train_digest':common.SHA(Path(a.pairs).read_bytes())}
    print('FREEZE '+json.dumps(freeze),file=sys.stderr,flush=True)
    stats={'train_derived_calibration':describe(base_probs,candidate_probs,y,sh,c8.threshold,config)}
    # All production-relevant checks are separate from selection. Long V2 decisions are unchanged by design.
    v=v2['validation']
    vsmall=[x for x in v if len(x.text)<=30]
    if len(vsmall)!=252:
        raise ValueError('V2 short footprint changed')
    stats['frozen_v2_short']=describe(*preds(c8,m,vsmall),c8.threshold,config)
    old_control=list(common.dedup(olddev+pubdev).values())
    stats['legacy_development']=describe(*preds(c8,m,old_control),c8.threshold,config)
    if a.independent:
        common.verified(a.independent,AUDIT)
        rows=paired.csv_rows(a.independent,',')
        if len(rows)!=19 or any(x['expected']!='OOD' for x in rows):
            raise ValueError('Unexpected independent source')
        audit=[common.Case(x['text'],1,x['source_id'],'independent_ood') for x in rows]
        if any(common.key(x.text) in train_text|cal_text for x in audit):
            raise ValueError('Independent source overlaps train input')
        stats['source_disjoint_ood']=describe(*preds(c8,m,audit),c8.threshold,config)
    if a.eval:
        common.verified(a.eval,paired.AUDIT_SHA)
        rows=paired.csv_rows(a.eval)
        retained,drops=paired.overlap_indices(rows,tr+cal,usable)
        if len(retained)<25:
            raise ValueError('Authored audit too small after exclusions')
        items=[common.Case(r[k],i,r['family'],'independent_authored') for r in retained for i,k in enumerate(('review','everyday'))]
        metrics=describe(*preds(c8,m,items),c8.threshold,config)
        metrics['retained_pairs']=len(retained)
        metrics['dropped_pairs']=drops
        stats['independent_authored_pairs']=metrics
    new_pairs=[
       ('Эскалатор дёргался на подъёме','Встречаемся у эскалатора'),
       ('Миксер не разбрызгивает','Достань миксер к завтраку'),
       ('В химчистке убрали пятно','К химчистке подойди в семь'),
       ('У самоката тугой тормоз','Самокат пристегни у входа'),
       ('Суп принесли едва тёплым','Суп поставь ближе к плите'),
       ('Чайник выключился сам','Не забудь включить чайник'),
       ('Абонемент оформили молча','Абонемент оставь у охраны'),
       ('Лифт ехал без рывков','Подожди лифт на втором'),
       ('Контейнер не протекает','Контейнер забери в пятницу'),
       ('У ковша болтается ручка','Убери ковш до вечера'),
    ]
    novel=[common.Case(t,i,'novel-paraphrase','authored_qa') for pair in new_pairs for i,t in enumerate(pair)]
    existing={common.key(p[k]) for p in usable for k in ('review_text','ood_text')}|train_text|cal_text
    novel=[x for i in range(0,len(novel),2) if all(common.key(z.text) not in existing for z in novel[i:i+2]) for x in novel[i:i+2]]
    stats['fresh_controlled_paraphrases']=describe(*preds(c8,m,novel),c8.threshold,config)
    small=stats['frozen_v2_short']
    lineage=stats['legacy_development']
    checks={
        'minimum_250_short_reviews':small['short_candidate_retained']>=250,
        'no_new_legacy_ood_passthroughs':lineage['changed']['new_ood_passthroughs']==0,
        'no_new_legacy_review_rejections':lineage['changed']['new_reviews_rejected']==0,
        'independent_source_audited': 'source_disjoint_ood' in stats,
        'independent_source_not_degraded': 'source_disjoint_ood' in stats and stats['source_disjoint_ood']['changed']['new_ood_passthroughs']==0,
        'independent_source_substantial_ood_detection': 'source_disjoint_ood' in stats and stats['source_disjoint_ood']['candidate_confusion'][1][1]>=17,
    }
    print(json.dumps({'freeze':freeze,'comparisons':stats,'screening_checks':checks,'production_eligible':False},
                    ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','natural','manifest','massive','pairs'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('independent','eval','v2','short-v2','full-v2'):
        p.add_argument('--'+k,type=Path)
    main(p.parse_args())
