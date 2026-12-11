import re
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_SHA = 'a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae'
EXPECTED = {
    'train': (172808, 'd5878da0ca70255573a1eb272a3814e292c03f7777cad327c33b52a6c7faed09'),
    'validation': (30496, 'a2bd187bf6bdf1db2ea770d7f95d7c567bc8b504787a1f88ddc6c7929c06b849'),
    'test': (20888, '84b16378a848d3cfd8d6a1d04869f03318607332f511334f00367dcf2b35e3cf'),
}


def clean(x):
    x = re.sub(r'<[^>]+>|https?://\S+|www\.\S+|\S+@\S+', ' ', str(x)[:10000])
    return re.sub(r'\s+', ' ', x).strip()


def verify_splits(parts):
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


def export_splits(path, out):
    import json
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = splits(path)
    for name, frame in zip(EXPECTED, parts):
        frame[['row_id','text','sentiment']].to_csv(out/(name+'.csv'), index=False)
    (out/'manifest.json').write_text(json.dumps({'source_sha256':EXPECTED_SHA,'preprocessing_version':1,'splits':verify_splits(parts)}, indent=2))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    export_splits(a.data, a.out)
