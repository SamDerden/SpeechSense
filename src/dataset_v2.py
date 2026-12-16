"""Deterministic candidate V2; historical V1 remains unchanged."""
import argparse,gzip,hashlib,json,re,unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np
A='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae'
C='278331311337853fc1291bbb97e95e3417ef080915d282c9529f7824a4e8a9c3'
NAMES=('train','validation','test')
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def clean(x): return ' '.join(re.sub(r'<[^>]+>|https?://\S+|www\.\S+|\S+@\S+',' ',str(x)[:10000]).split())
def norm(x): return ' '.join(re.sub(r'[^\w\s]','',unicodedata.normalize('NFKC',x).casefold().replace('ё','е')).split())
def counts(d): return {str(k):int(v) for k,v in d.sentiment.value_counts().items()}
def build(raw):
    if not raw.sentiment.dropna().isin([0,1,2]).all(): raise ValueError('Invalid labels')
    d=raw[['text','sentiment','source_dataset','product_id']].dropna(subset=['text','sentiment']).copy(); d['row_id']=d.index; missing=len(raw)-len(d)
    d['raw_key']=d.text.map(lambda x:hashlib.sha256(str(x).encode()).hexdigest()); d['text']=d.text.map(clean); d['key']=d.text.map(norm)
    short=d.key.str.len()<10; short_counts=counts(d[short]); d=d[~short].copy()
    bad=d.groupby('key').sentiment.transform('nunique')>1; conflict=d[bad]; d=d[~bad].copy()
    parent=list(range(len(raw)))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    for key in ('key','raw_key'):
        for _,ids in d[d[key].duplicated(keep=False)].groupby(key).row_id:
            vals=ids.tolist()
            for i in vals[1:]: union(vals[0],i)
    prod=d.dropna(subset=['source_dataset','product_id'])
    for _,g in prod.groupby(['source_dataset','product_id']):
        ids=g.row_id.tolist()
        for i in ids[1:]: union(ids[0],i)
    u=d.drop_duplicates('key').copy(); u['sentiment']=u.sentiment.astype(int)
    print('deduplicated',len(u),flush=True); buckets=defaultdict(list); keys=dict(zip(u.row_id,u.key)); eligible=0
    for i,k in zip(u.row_id,u.key):
        w=k.split()
        if len(w)>=5:
            eligible+=1; buckets[('p',tuple(w[:5]))].append(i); buckets[('s',tuple(w[-5:]))].append(i)
    seen=set(); matches=[]; skipped=0; skipped_pairs=0
    for ids in buckets.values():
        if len(ids)>30: skipped+=1; skipped_pairs+=len(ids)*(len(ids)-1)//2; continue
        for i,j in combinations(ids,2):
            pair=(min(i,j),max(i,j))
            if pair in seen: continue
            seen.add(pair); x,y=keys[i].split(),keys[j].split(); a=set(zip(x,x[1:],x[2:])); b=set(zip(y,y[1:],y[2:]))
            if min(len(a),len(b))/max(len(a),len(b))>=.8 and len(a&b)/len(a|b)>=.8: union(i,j); matches.append(pair)
    print('near checked',len(seen),len(matches),flush=True); buckets.clear(); keys.clear(); u['group_id']=u.row_id.map(find)
    # Greedy class-deficit allocation: largest groups first, seeded tie order.
    hist=pd.crosstab(u.group_id,u.sentiment).reindex(columns=[0,1,2],fill_value=0)
    arr=hist.to_numpy(); rng=np.random.default_rng(42); order=rng.permutation(len(hist)); order=order[np.argsort(-arr[order].sum(1),kind='stable')]
    target=np.array([.75,.15,.10])[:,None]*arr.sum(0); remaining=target.copy(); assignment={}
    for idx in order:
        v=arr[idx]; scores=((2*remaining*v-v*v)/np.maximum(target,1)).sum(1); k=int(scores.argmax()); remaining[k]-=v; assignment[int(hist.index[idx])]=NAMES[k]
    print('allocated',len(assignment),flush=True); u['split_v2']=u.group_id.map(assignment); parts={n:u[u.split_v2==n].sort_values('row_id').reset_index(drop=True) for n in NAMES}
    cols=('row_id','raw_key','text','key','group_id'); sets={n:{k:set(f[k]) for k in cols} for n,f in parts.items()}; overlap={}
    for a,b in combinations(NAMES,2):
        v={k:len(sets[a][k]&sets[b][k]) for k in cols}; overlap[a+'/'+b]=v
        if any(v.values()): raise ValueError(f'Leakage: {v}')
    owner={i:n for n,f in parts.items() for i in f.row_id}
    if any(owner[i]!=owner[j] for i,j in matches): raise ValueError('Near duplicate leakage')
    for n,f in parts.items():
        if set(f.sentiment)!={0,1,2} or f.key.duplicated().any(): raise ValueError(n)
    duplicate=d[d.duplicated('key')]
    info={'protocol':'V2-candidate','seed':42,'raw_rows':len(raw),'raw_class_counts':counts(raw),'missing_required_rows':missing,'short_rows':int(short.sum()),'short_class_counts':short_counts,'conflicting_rows':len(conflict),'conflicting_keys':int(conflict.key.nunique()),'conflicting_class_counts':counts(conflict),'duplicate_rows_removed':len(duplicate),'duplicate_class_counts':counts(duplicate),'retained_rows':len(u),'groups':int(u.group_id.nunique()),'max_group_size':int(u.group_id.value_counts().max()),'source_product_groups':int(prod.groupby(['source_dataset','product_id']).ngroups),'near_search':{'algorithm':'global exact first/last five tokens, token trigram Jaccard >= .8','cap':30,'eligible':eligible,'pairs_compared':len(seen),'matches':len(matches),'skipped_buckets':skipped,'skipped_pair_upper_bound':skipped_pairs,'limitations':'Non-exhaustive; misses nonmatching prefixes/suffixes, short texts and oversized buckets.'},'pairwise_overlap':overlap,'splits':{n:{'rows':len(f),'class_counts':counts(f),'source_counts':{str(k):int(v) for k,v in f.source_dataset.value_counts().items()},'row_id_sha256':hashlib.sha256('\n'.join(map(str,f.row_id)).encode()).hexdigest()} for n,f in parts.items()}}
    return parts,info

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',required=True); a=p.parse_args()
    if sha(a.data)!=A: raise ValueError('Archive SHA')
    with gzip.open(a.data,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=C: raise ValueError('CSV SHA')
    raw=pd.read_csv(a.data,low_memory=False)
    if raw.shape!=(224264,15): raise ValueError('Source shape')
    parts,info=build(raw); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    pd.concat([f[['row_id','group_id','sentiment']].assign(split=n) for n,f in parts.items()]).sort_values('row_id').to_csv(out/'split_manifest.csv',index=False)
    info.update(archive_sha256=A,csv_sha256=C,split_manifest_sha256=sha(out/'split_manifest.csv'),raw_shape=list(raw.shape),missing_by_column={k:int(v) for k,v in raw.isna().sum().items()})
    (out/'data_audit.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)); print(json.dumps(info,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
