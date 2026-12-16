import re
import os
import hashlib
import unicodedata
from itertools import combinations
import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_CSV_SHA = '278331311337853fc1291bbb97e95e3417ef080915d282c9529f7824a4e8a9c3'
EXPECTED_BYTES = 116681042
EXPECTED_SHA = 'a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae'
EXPECTED = {
    'train': (172808, 'd5878da0ca70255573a1eb272a3814e292c03f7777cad327c33b52a6c7faed09'),
    'validation': (30496, 'a2bd187bf6bdf1db2ea770d7f95d7c567bc8b504787a1f88ddc6c7929c06b849'),
    'test': (20888, '84b16378a848d3cfd8d6a1d04869f03318607332f511334f00367dcf2b35e3cf'),
}


def clean(x):
    x = re.sub(r'<[^>]+>|https?://\S+|www\.\S+|\S+@\S+', ' ', str(x)[:10000])
    return re.sub(r'\s+', ' ', x).strip()


def data_protocol():
    value=os.environ.get('SPEECHSENSE_DATA_PROTOCOL','V1')
    if value not in ('V1','V2'): raise ValueError('Unknown data protocol')
    return value


def protocol_fields():
    value=data_protocol()
    if value=='V2':
        from dataset_v2_loader import MANIFEST_SHA
        return {'data_protocol':value,'split_manifest_sha256':MANIFEST_SHA}
    return {'data_protocol':value}


def verify_splits(parts):
    if data_protocol()=='V2':
        from dataset_v2_loader import verify
        return verify(parts)
    result = {}
    seen = set()
    keys = set()
    for name, frame in zip(EXPECTED, parts, strict=True):
        ids = sorted(frame.row_id.tolist())
        digest = hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()
        if (len(ids), digest) != EXPECTED[name] or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f'Split mismatch: {name}: {len(ids)} {digest}')
        if frame.key.duplicated().any() or keys.intersection(frame.key):
            raise ValueError(f'Text leakage: {name}')
        seen.update(ids)
        keys.update(frame.key)
        result[name] = {'rows': len(ids), 'row_id_sha256': digest, 'class_counts': {str(k): int(v) for k,v in frame.sentiment.value_counts().items()}}
    return result


def splits(path):
    if data_protocol()=='V2':
        from dataset_v2_loader import load
        manifest=os.environ.get('SPEECHSENSE_V2_MANIFEST')
        if not manifest: raise ValueError('SPEECHSENSE_V2_MANIFEST is required for V2')
        return load(path,manifest)
    with open(path, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != EXPECTED_SHA:
            raise ValueError('Source dataset SHA-256 mismatch')
    df = pd.read_csv(path, compression='gzip', low_memory=False)
    if not {'text', 'sentiment', 'split'}.issubset(df.columns) or not df.sentiment.dropna().isin([0,1,2]).all() or not df.split.isin(['train','validation']).all():
        raise ValueError('Invalid dataset schema or labels')
    df = df.dropna(subset=['text', 'sentiment']).copy()
    df['row_id'] = df.index
    df['text'] = df.text.map(clean)
    df = df[df.text.str.len() >= 10].copy()
    df['key'] = df.text.str.casefold()
    df = df[df.groupby('key').sentiment.transform('nunique') == 1]
    test = df[df.split == 'validation'].drop_duplicates('key')
    pool = df[df.split == 'train'].drop_duplicates('key')
    pool = pool[~pool.key.isin(test.key)]
    train, val = train_test_split(pool, test_size=.15, random_state=42, stratify=pool.sentiment)
    verify_splits((train, val, test))
    return train, val, test


def audit_residual_overlap(parts, max_pairs_per_group=1000):
    """Bounded additional audit; never mutates V1. Only aggregate outputs."""
    if max_pairs_per_group < 1:
        raise ValueError("Invalid group pair cap")
    def normalize(text):
        return " ".join(re.sub(r"[^\w\s]","",unicodedata.normalize("NFKC",text).casefold().replace("ё","е")).split())
    def shingles(text):
        words=text.split()
        return set(zip(words,words[1:],words[2:])) if len(words)>=3 else {(w,) for w in words}
    named={}
    for name,frame in zip(EXPECTED,parts,strict=True):
        named[name]=frame[["row_id","text","sentiment","source_dataset","product_id"]].copy()
        named[name]["normalized"]=named[name].text.map(normalize)
    result=[]
    for a,b in combinations(named,2):
        x,y=named[a],named[b]
        keys={k for k in set(x.normalized)&set(y.normalized) if len(k)>=10}
        left=x[x.normalized.isin(keys)]
        right=y[y.normalized.isin(keys)]
        llabels=left.groupby("normalized").sentiment.agg(lambda v:set(v))
        rlabels=right.groupby("normalized").sentiment.agg(lambda v:set(v))
        xp=x.dropna(subset=["product_id"]).assign(pid=lambda z:z.product_id.astype(str))
        yp=y.dropna(subset=["product_id"]).assign(pid=lambda z:z.product_id.astype(str))
        ids=set(xp.pid)&set(yp.pid)
        groups=set(zip(xp.source_dataset,xp.pid))&set(zip(yp.source_dataset,yp.pid))
        xg=xp.groupby(["source_dataset","pid"])
        yg=yp.groupby(["source_dataset","pid"])
        pairs=skipped=hits=same=0
        hitx,hity=set(),set()
        for group in groups:
            xx,yy=xg.get_group(group),yg.get_group(group)
            if len(xx)*len(yy)>max_pairs_per_group:
                skipped+=1
                continue
            xsh=[(r.row_id,r.sentiment,shingles(r.normalized)) for r in xx.itertuples()]
            ysh=[(r.row_id,r.sentiment,shingles(r.normalized)) for r in yy.itertuples()]
            for i,l,ss in xsh:
                for j,m,tt in ysh:
                    pairs+=1
                    if not ss or not tt or min(len(ss),len(tt))/max(len(ss),len(tt))<.8:
                        continue
                    if len(ss&tt)/len(ss|tt)>=.8:
                        hits+=1
                        same+=int(l==m)
                        hitx.add(i)
                        hity.add(j)
        result.append(dict(pair=[a,b],normalized_keys=len(keys),left_rows=len(left),right_rows=len(right),
            keys_with_label_disagreement=sum(llabels[k]!=rlabels[k] for k in keys),
            shared_product_ids=len(ids),shared_source_product_groups=len(groups),
            left_product_rows=int(xp.pid.isin(ids).sum()),right_product_rows=int(yp.pid.isin(ids).sum()),
            within_product_pairs_compared=pairs,groups_skipped_above_cap=skipped,
            near_duplicate_pairs_jaccard_ge_0_8=hits,near_duplicate_left_rows=len(hitx),near_duplicate_right_rows=len(hity),
            near_duplicate_same_label_pairs=same))
    return {"protocol":"V1","group_pair_cap":max_pairs_per_group,"comparisons":result,
        "limitations":"Bounded within-source/product comparisons only; not exhaustive cross-product search. Product overlap alone is not leakage. F1 impact requires controlled retraining."}


def export_splits(path, out):
    import json
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = splits(path)
    for name, frame in zip(EXPECTED, parts):
        tmp=out/(name+'.tmp')
        frame[['row_id','text','sentiment']].to_csv(tmp,index=False)
        tmp.replace(out/(name+'.csv'))
    tmp=out/'manifest.tmp'
    tmp.write_text(json.dumps({'source_sha256':EXPECTED_SHA,'csv_sha256':EXPECTED_CSV_SHA,'preprocessing_version':2 if data_protocol()=='V2' else 1, **protocol_fields(),'splits':verify_splits(parts)}, indent=2))
    tmp.replace(out/'manifest.json')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    export_splits(a.data, a.out)
