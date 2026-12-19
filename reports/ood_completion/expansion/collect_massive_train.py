"""Reproduce the weak MASSIVE Train subset to stdout (CSV, no private text)."""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import sys
import unicodedata
import zipfile

URL='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz'
UPSTREAM_SHA='7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8'
ARCHIVE_SHA='9ff6923aaff081d7cc649e44806c4de382230c371b857f2ad7d196f0d5964dc6'
SALT='speechsense-public-ood-v1-2026-12-17'
SCENARIOS=frozenset(('alarm','calendar','datetime','email','iot','lists','music','news','play','qa','transport','weather'))

def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def norm(s):
    return re.sub(r'[^\w]+','',unicodedata.normalize("NFKC",s).casefold().replace("ё","е"))

def check(path,expected):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError('Unexpected public or archive SHA')

def collect(upstream, existing):
    check(upstream, UPSTREAM_SHA)
    check(existing, ARCHIVE_SHA)
    groups=set()
    with zipfile.ZipFile(existing) as z, z.open('public/external_sample.jsonl') as f:
        for line in f:
            m=re.search(rb'"group_id"\s*:\s*("(?:[^"\\]|\\.)*")',line)
            if m is None:
                raise ValueError('Missing provenance group')
            groups.add(json.loads(m.group(1)))
    rows=[]
    with tarfile.open(upstream) as tar:
        member=tar.getmember('1.0/data/ru-RU.jsonl')
        if not member.isfile() or not 0<member.size<50_000_000:
            raise ValueError('Unexpected MASSIVE archive member')
        with tar.extractfile(member) as f:
            for raw in f:
                # Match original split metadata before processing its utterance.
                if not re.search(rb'"partition"\s*:\s*"train"',raw):
                    continue
                x=json.loads(raw)
                if x['partition']!='train' or x['scenario'] not in SCENARIOS:
                    continue
                gid=f"massive:{x['id']}"
                if gid in groups or int(sha(f'{SALT}|split|{gid}')[:8],16)%10>=4:
                    continue
                s=x['utt'].strip()
                if 2<=len(s)<=240 and not re.search(r'https?://|\S+@\S+|\d[\d ()+-]{7,}\d',s):
                    rows.append((gid,'massive_ru-RU',x['intent'],'upstream_intent_weak_ood','CC-BY-4.0',s))
    out=io.StringIO(newline='')
    writer=csv.writer(out)
    writer.writerow(['group_id','source','category','label_origin','license','text'])
    seen=set()
    for row in sorted(rows,key=lambda x:sha('ood-v3|'+x[0])):
        k=norm(row[-1])
        if k and k not in seen:
            seen.add(k)
            writer.writerow(row)
    if len(seen)!=3304:
        raise ValueError('Unexpected public Train uniqueness count')
    return out.getvalue().encode('utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream',required=True)
    p.add_argument('--existing',required=True)
    a=p.parse_args()
    sys.stdout.buffer.write(collect(a.upstream,a.existing))
