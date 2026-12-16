"""Read the fixed V2 candidate split; never regenerate or shuffle membership at training time."""
import hashlib
from itertools import combinations
from pathlib import Path
import pandas as pd
from dataset_v2 import A, NAMES, sha, clean, norm, counts

MANIFEST_SHA = '6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
EXPECTED = {
    'train': (167999, 'a8eafbe19b52c19e8087b9bbbe1ff4c37e1e28e6f7c3a82dfa30077d042059a7'),
    'validation': (33599, '4c30c7a1b4a639d38898b8b6815e8e73412644bc7df0ea192e6022bb583cd2c3'),
    'test': (22400, '1e3f6eed51b962d0804b96ef679752355b958926eec8533c64098e83241a028f'),
}

def verify(parts):
    result = {}; seen_ids=set(); seen_keys=set(); seen_groups=set(); seen_products=set()
    for name, f in zip(NAMES, parts, strict=True):
        ids=f.row_id.tolist(); digest=hashlib.sha256('\n'.join(map(str,ids)).encode()).hexdigest()
        keys=set(f.key); groups=set(f.group_id)
        prod=f.dropna(subset=['source_dataset','product_id']); products=set(zip(prod.source_dataset,prod.product_id))
        if (len(ids),digest)!=EXPECTED[name] or len(set(ids))!=len(ids) or set(ids)&seen_ids:
            raise ValueError(f'V2 row membership mismatch: {name}')
        if len(keys)!=len(f) or keys&seen_keys or groups&seen_groups or products&seen_products:
            raise ValueError(f'V2 leakage: {name}')
        if set(f.sentiment)!={0,1,2}: raise ValueError(f'V2 label mismatch: {name}')
        seen_ids.update(ids); seen_keys.update(keys); seen_groups.update(groups); seen_products.update(products)
        result[name]={'rows':len(ids),'row_id_sha256':digest,'class_counts':counts(f),'protocol':'V2','split_manifest_sha256':MANIFEST_SHA}
    return result

def load(path, manifest_path):
    if sha(path)!=A: raise ValueError('V2 archive checksum mismatch')
    if sha(manifest_path)!=MANIFEST_SHA: raise ValueError('V2 split manifest checksum mismatch')
    m=pd.read_csv(manifest_path)
    if list(m.columns)!=['row_id','group_id','sentiment','split'] or m.row_id.duplicated().any() or set(m.split)!=set(NAMES):
        raise ValueError('V2 split manifest schema mismatch')
    raw=pd.read_csv(path,compression='gzip',low_memory=False)
    if raw.shape!=(224264,15) or not m.row_id.between(0,len(raw)-1).all(): raise ValueError('V2 source schema mismatch')
    raw['row_id']=raw.index; raw=raw.rename(columns={'split':'source_split'})
    f=m.merge(raw,on='row_id',how='left',validate='one_to_one',suffixes=('','_original'))
    if not f.sentiment.eq(f.sentiment_original).all() or f.text.isna().any(): raise ValueError('V2 source labels mismatch')
    f=f.drop(columns='sentiment_original'); f['text']=f.text.map(clean); f['key']=f.text.map(norm)
    parts=tuple(f[f.split==name].sort_values('row_id').reset_index(drop=True) for name in NAMES)
    verify(parts)
    return parts
