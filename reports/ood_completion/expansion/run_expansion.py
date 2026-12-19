"""CPU-only experiment: expand OOD Train and compare a learned overlay against frozen Char C8.

Inputs are read-only private data. This runner does not load either project Test for fitting or evaluation, activate a
bot, save model vocabularies, or grant release eligibility. Metrics only on stdout.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import resource
import sys
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

from src.ood_policy_v2 import clean_text
from src.ood_portable import PortableOOD
from reports.ood_completion.expansion.scope_contrasts import Case, FIXTURES, authored

PRIOR_SHA = '7da5d9ca3c43e692ada1a1050ee223c0ee160f682becb063e330858aa3c4f1f7'
NATURAL_SHA = '9ff6923aaff081d7cc649e44806c4de382230c371b857f2ad7d196f0d5964dc6'
C8_SHA = 'cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf'
MANIFEST_SHA = '6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
QA_SOURCE_SHA = 'a1cc346039fec8d38f118fdcef809f893625c36a7d07cf78eed122328384926e'
MASSIVE_CSV_SHA = 'c8d2536d90c768939bcda340d07c09de0bd1a44d02b5060a172822fbf588e56a'
SHORT_SHA = '55123d1fbd123fc7ef235c82a2f286ca07b5b47b347beef51185b73b1c1d92f3'
DATA_SHA = 'd1f480ee08254e923bce373011aade3003fdb331b44c16b7ee829a5d3a7d79d7'
SHA = lambda b: hashlib.sha256(b).hexdigest()

def verified(path, expected):
    with open(path, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected checksum for {Path(path).name}')

def key(text):
    return re.sub(r'[^\w]+', '', unicodedata.normalize("NFKC", text).casefold().replace('ё','е'))

def dedup(rows):
    out = {}
    conflicting = set()
    for row in rows:
        k = key(clean_text(row.text))
        if not k:
            continue
        if k in out and out[k].label != row.label:
            conflicting.add(k)
        out.setdefault(k, row)
    return {k: v for k, v in out.items() if k not in conflicting}

def original_rows(archive, manifest):
    tr, dv = [], []
    with archive.open('ood_completion/expanded/research_dataset_private.csv') as f:
        for raw in f:
            if raw.lower().startswith(b'row_id,'):
                fields = next(csv.reader([raw.decode('utf-8')]))
                break
        for row in csv.DictReader(io.TextIOWrapper(f, encoding='utf-8'), fieldnames=fields):
            # Archived OOD holdout is not used. Sentiment rows must additionally prove Train provenance.
            phase = row['split']
            if phase not in ('train', 'validation'):
                continue
            label = int(row['label'])
            src = row['source']
            if row['category'].startswith('review_'):
                m = manifest.get(row['row_id'].removeprefix('review:'))
                if label != 0 or (not m or m[:2] != ('train', row['category'][-1])):
                    raise ValueError('Unverified sentiment Train provenance in prior archive')
                src = 'verified_v2_train_reviews'
            elif label != 1:
                continue  # historical ID includes non-review dialogs/news: never train scope on those
            c = Case(row['clean'], label, row['group_id'], src)
            (tr if phase == 'train' else dv).append(c)
    return tr, dv

def public_development(archive):
    train, dev = [], []
    with archive.open('public/external_sample.jsonl') as f:
        for raw in f:
            if not re.search(rb'"split"\s*:\s*"development"', raw):
                continue
            r = json.loads(raw)
            if r['split'] != 'development':
                raise ValueError('Public development allowlist mismatch')
            g = str(r['group_id'])
            row = Case(clean_text(r['text']), int(r['label']), g, str(r['source']))
            if int(SHA(('dev-v1:'+g).encode())[:8], 16) % 4 == 0:
                dev.append(row)
            elif row.label == 1:  # no legacy general utterances labelled ID in scope training
                train.append(row)
    return train, dev

def massive_train(path, archive):
    import gzip
    with gzip.open(path,'rb') as f:
        csv_bytes=f.read(1_000_001)
    if len(csv_bytes)>1_000_000 or SHA(csv_bytes)!=MASSIVE_CSV_SHA:
        raise ValueError('Unexpected public weak Train bytes')
    all_old_groups = set()
    with archive.open('public/external_sample.jsonl') as f:
        for raw in f:
            # Grab only group identifiers from the frozen source archive.
            m=re.search(rb'"group_id"\s*:\s*("(?:[^"\\]|\\.)*")',raw)
            if m is None:
                raise ValueError('Missing source group metadata')
            all_old_groups.add(str(json.loads(m.group(1))))
    eligible = []
    with io.StringIO(csv_bytes.decode('utf-8'),newline='') as f:
        for record in csv.DictReader(f):
            g = record['group_id']
            if (not g.startswith('massive:') or g in all_old_groups or
                int(SHA(('speechsense-public-ood-v1-2026-12-17|split|'+g).encode())[:8],16)%10 >= 4
                or record['source']!='massive_ru-RU' or record['license']!='CC-BY-4.0'
                or record['label_origin']!='upstream_intent_weak_ood'):
                raise ValueError('Unexpected public weak Train group/source')
            eligible.append(Case(clean_text(record['text']),1,g,'massive_ru_train_weak_ood'))
    if len(eligible)!=3304 or len({r.family for r in eligible})!=3304:
        raise ValueError('Unexpected public weak Train size')
    return eligible

def sentiment_rows(data, manifest, expected_train=36000, expected_validation=33599, max_chars=None):
    """The private export contains only Train and Validation, never Test."""
    import gzip
    result = {'train': [], 'validation': []}
    seen = set()
    with gzip.open(data, 'rt', encoding='utf-8', newline='') as f:
        for record in csv.DictReader(f):
            row, phase, sent = (record[k] for k in ('row_id', 'split', 'sentiment'))
            if phase not in result or (phase, sent, record['group_id']) != manifest.get(row) or row in seen:
                raise ValueError('Unverified or duplicate row in the allowlisted export')
            seen.add(row)
            t = clean_text(record['text'])
            if max_chars is not None and (not t or len(t)>max_chars):
                raise ValueError('Outside short subset length bound')
            result[phase].append(Case(t, 0, 'v2:'+row, f'v2:{phase}:{sent}'))
    if len(result['train']) != expected_train or len(result['validation']) != expected_validation:
        raise ValueError('Unexpected frozen V2 export sizes')
    if expected_validation and {i for i in seen if manifest[i][0]=='validation'} != {i for i in manifest if manifest[i][0]=='validation'}:
        raise ValueError('Incomplete frozen V2 Validation IDs')
    return result

def stat(y, p, d):
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y,d,labels=[0,1]).ravel()]
    den = lambda num, total: round(num/total, 7) if total else None
    return dict(n=len(y), confusion=[[tn,fp],[fn,tp]], frr=den(fp,tn+fp), far=den(fn,fn+tp),
                recall_id=den(tn,tn+fp), recall_ood=den(tp,tp+fn),
                macro_f1=round(float(f1_score(y,d,labels=[0,1],average='macro',zero_division=0)),7),
                auroc_ood=round(float(roc_auc_score(y,p)),7) if tn+fp and fn+tp else None,
                auprc_ood=round(float(average_precision_score(y,p)),7) if tn+fp and fn+tp else None)

def fit(train):
    v = FeatureUnion([
        ('char',TfidfVectorizer(analyzer='char',ngram_range=(2,5),max_features=38000,min_df=2,sublinear_tf=True)),
        ('word',TfidfVectorizer(analyzer='word',ngram_range=(1,2),max_features=22000,min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b')),
    ])
    m = Pipeline([('features',v), ('lr',LogisticRegression(C=4,solver='liblinear',max_iter=400,class_weight='balanced',random_state=20261219))])
    weights = np.array([.50 if x.source in ('synthetic_author_v1','massive_ru_train_weak_ood') else (3. if x.label==0 and len(x.text)<=30 else 1.) for x in train])
    m.fit([clean_text(x.text) for x in train], [x.label for x in train], lr__sample_weight=weights)
    return m

def main(args):
    started = monotonic()
    for f, h in [(args.prior, PRIOR_SHA),(args.natural,NATURAL_SHA),(args.manifest,MANIFEST_SHA)]:
        verified(f,h)
    manifest = {r['row_id']:(r['split'], r['sentiment'], r['group_id']) for r in csv.DictReader(open(args.manifest,encoding='utf-8'))
                if r['split'] in ('train','validation')}
    with zipfile.ZipFile(args.prior) as prior, zipfile.ZipFile(args.natural) as natural:
        raw = natural.read('experiment/candidate_private.json')
        if SHA(raw) != C8_SHA:
            raise ValueError('Untrusted C8 bytes')
        c8 = PortableOOD(json.loads(raw))
        if not np.isclose(c8.threshold, .275, rtol=0, atol=1e-14) or c8.policy != 'model_only':
            raise ValueError('Unexpected C8 production control')
        old_train, old_dev = original_rows(prior,manifest)
        pub_train, pub_dev = public_development(natural)
        weak = massive_train(args.massive,natural) if args.massive else []
    synth, ambiguous = authored()
    extra = {'train': [], 'validation': []}
    if args.v2:
        verified(args.v2,DATA_SHA)
        extra = sentiment_rows(args.v2,manifest)
    if args.short_v2:
        verified(args.short_v2,SHORT_SHA)
        short = sentiment_rows(args.short_v2,manifest,3274,0,50)['train']
        rows = {r.family:r for r in extra['train']}
        for r in short:
            if r.family in rows and r != rows[r.family]:
                raise ValueError('Conflicting data for repeated frozen Train row')
            rows[r.family]=r
        extra['train']=list(rows.values())
    qa = list(FIXTURES)
    eval_keys = {key(clean_text(r.text)) for r in qa+old_dev+pub_dev+extra['validation']}
    eval_keys.discard('')
    eval_groups = {x.family for x in old_dev+pub_dev}
    # V2 core split is already group-disjoint. Negative/positive synthetic fixtures are independently authored.
    # Reject exact normalized overlap AND very near character matches against the novel QA family.
    from difflib import SequenceMatcher
    qa_keys = list(dedup(qa))
    def near_qa(k):
        return any(.84 <= len(k)/len(q) <= 1/.84 and SequenceMatcher(None,k,q,autojunk=False).ratio() >= .88
                   for q in qa_keys if q)
    reviewed = old_train+pub_train+synth+weak
    added = []
    if args.v2:
        by_slice = {}
        for case in extra['train']:
            s = (case.source, len(case.text)<=30)
            by_slice.setdefault(s, []).append(case)
        # Deterministic downsampling, favor minority-neutral and short reviews.
        for (src,short), rows in sorted(by_slice.items()):
            rows.sort(key=lambda r: SHA(('v2-ood-expand-2026-12-19:'+r.family).encode()))
            cap = 16000
            added.extend(rows[:cap])
    train = [r for k,r in dedup(reviewed+added).items()
             if k not in eval_keys and r.family not in eval_groups and not near_qa(k)]
    if not train:
        raise ValueError('Empty training corpus')
    print(f'TRAIN_READY unique={len(train)}',file=sys.stderr,flush=True)
    fit_start=monotonic()
    model = fit(train)
    print('FIT_COMPLETE',file=sys.stderr,flush=True)
    fit_seconds=monotonic()-fit_start
    # Fixed variants; no tuning on novel scope QA or frozen V2 Validation.
    variants = {'char_c8': (0.,0.,0.),
                'scope_model_research_only': (-1.,0.,0.),
                'overlay_conservative': (.5,.985,.01),
                'overlay_moderate': (.515,.95,.05),
                'overlay_balanced': (.515,.78,.28),
                'overlay_reject_only': (.275,.78,0.)}
    grid = args.v2 is not None
    def predict(rows):
        texts=[clean_text(x.text) for x in rows]
        p=np.concatenate([c8.predict_proba(texts[i:i+768])[:,1] for i in range(0,len(texts),768)])
        q=np.concatenate([model.predict_proba(texts[i:i+768])[:,1] for i in range(0,len(texts),768)])
        return p,q,np.array([x.label for x in rows]),np.array([len(t)<=30 for t in texts])
    def score(p,q,sh,settings):
        cap,reject,rescue=settings
        if reject==0:
            s=q if cap<0 else p
            return s, s>(.5 if cap<0 else c8.threshold)
        # Learn both directions: reject only at very high scope confidence;
        # rescue potentially valid SHORT reviews only when C8 is borderline.
        s = np.where(q >= reject, 1., np.where(sh & (p <= cap) & (q <= rescue), 0., p))
        return s, s>c8.threshold
    control = list(dedup(old_dev+pub_dev).values())
    sets = {'legacy_public_dev_plus_verified_reviews':control, 'authored_qa':qa}
    if args.source_qa:
        verified(args.source_qa,QA_SOURCE_SHA)
        with args.source_qa.open('r',encoding='utf-8',newline='') as f:
            sr = list(csv.DictReader(f))
        if len(sr)!=19 or any(row['expected']!='OOD' for row in sr):
            raise ValueError('Unexpected independent source QA metadata')
        challenge=[Case(clean_text(row['text']),1,str(row['source_id']),'public_source_qa') for row in sr]
        train_keys=set(dedup(train))
        if any(key(r.text) in train_keys for r in challenge):
            raise ValueError('Training and independent QA exact overlap')
        sets['independent_source_qa']=challenge
    if grid:
        if sum(len(r.text)<=30 for r in extra['validation']) != 252:
            raise ValueError('Frozen short slice does not match historic reference')
        sets['v2_validation']=extra['validation']
    if args.source_qa_only:
        if 'independent_source_qa' not in sets:
            raise ValueError('--source-qa-only requires --source-qa')
        sets = {'independent_source_qa': sets['independent_source_qa']}
        variants = {k:variants[k] for k in ('char_c8','overlay_moderate')}
    report={'protocol':'development_only_no_test_no_deploy',
            'model_train_unique_n':len(train),
            'training_per_label':dict(Counter(r.label for r in train)),
            'training_provenance':dict(Counter(r.source for r in train)),
            'authored_case_count_raw':len(synth),'ambiguous_context_required_count':len(ambiguous),
            'comparison':{}, 'fit_s':round(fit_seconds,3),'full_v2_available':grid,
            'release_eligible':False}
    for name,rows in sets.items():
        p,q,y,sh=predict(rows)
        report['comparison'][name]={}
        for v,settings in variants.items():
            s,d=score(p,q,sh,settings)
            m=stat(y,s,d)
            m.update(short_id_n=int(((y==0)&sh).sum()),short_id_accepted=int(((y==0)&sh&~d).sum()))
            if name=='authored_qa':
                families={}
                for f in sorted({x.family for x in rows}):
                    indices=np.array([x.family==f for x in rows])
                    families[f]={'n':int(indices.sum()),'correct':int((d[indices]==y[indices]).sum())}
                m['families']=families
            if name=='v2_validation':
                m['id_rejected_by_sentiment']={str(i):sum(bool(rej) and row.source.endswith(f':{i}') for row,rej in zip(rows,d)) for i in range(3)}
            report['comparison'][name][v]=m
    report.update(elapsed_s=round(monotonic()-started,3),peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2))
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','natural','manifest'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--v2',type=Path)
    p.add_argument('--short-v2',type=Path)
    p.add_argument('--massive',type=Path)
    p.add_argument('--source-qa',type=Path)
    p.add_argument('--source-qa-only',action='store_true')
    main(p.parse_args())
