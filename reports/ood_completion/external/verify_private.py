"""Private exact-artifact acceptance. Mount inputs read-only, no network or private logs.
Works with only server dependencies; never marks a research artifact production eligible."""
import argparse,csv,gzip,hashlib,json,platform,time
from pathlib import Path
import numpy as np,scipy,sklearn
from src.ood_validation import measure
from src.ood_portable import PortableOOD
from src.ood_policy_v2 import clean_text
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=argparse.ArgumentParser()
for n in ('artifact','artifact-sha','dataset','dataset-sha','manifest','manifest-sha','reference','reference-sha','out'):p.add_argument('--'+n,required=True)
a=p.parse_args()
csv.field_size_limit(16_000_000)  # Bound verified private CSV fields; historical text can exceed the default.
for name in ('dataset','manifest','reference'):
    if sha(getattr(a,name))!=getattr(a,name+'_sha'):raise ValueError(name+' checksum mismatch')
with open(a.manifest,newline='',encoding='utf-8') as f:
    ids=[int(r['row_id']) for r in csv.DictReader(f) if r['split']=='validation']
assert len(ids)==33599 and len(set(ids))==len(ids)
wanted=set(ids);texts={}
with gzip.open(a.dataset,'rt',encoding='utf-8',newline='') as f:
    for i,r in enumerate(csv.DictReader(f)):
        if i in wanted:texts[i]=clean_text(r['text'])
assert len(texts)==len(ids)
with np.load(a.reference,allow_pickle=False) as ref:reference=(ref['p'],ref['d'])
assert reference[0].shape==reference[1].shape==(len(ids),)
t=time.monotonic();model=PortableOOD.load(a.artifact,a.artifact_sha);load=time.monotonic()-t
try:PortableOOD.load(a.artifact,'0'*64)
except ValueError:pass
else:raise AssertionError('checksum bypass')
r,_,_=measure(model,[texts[i] for i in ids],reference)
r.update(artifact_sha256=a.artifact_sha,load_seconds=load,environment={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},checksum_negative_test='PASS',scope='frozen private model: sentiment Validation V2 parity, not an independent quality test')
out=Path(a.out)
with out.open('x') as f:json.dump(r,f,indent=2)
print(json.dumps(r))
assert r['parity']['pass'] and r['parallel_equal']
