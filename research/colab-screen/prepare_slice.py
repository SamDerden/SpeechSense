"""Generate the private SpeechSense screening input from frozen V2, never exporting Test."""
import argparse,csv,gzip,hashlib,io,json,re,unicodedata,zipfile
from pathlib import Path
import pandas as pd

SEED=42
csv.field_size_limit(16 * 1024**2)
LIMITS={'train':24000,'validation':6000}
MANIFEST='6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
SOURCE='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae'
def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def scrub(x):
    s=unicodedata.normalize("NFKC", x[:10000])
    s=re.sub(r"<[^>]+>|https?://\S+|www\.\S+|\S+@\S+|(?<!\w)@[\w.]{2,}|(?<!\w)\+?\d[\d ()-]{8,}\d(?!\w)", ' ', s, flags=re.I)
    return ' '.join(s.split())
def key(s): return ' '.join(re.sub(r'[^\w\s]','',s.casefold().replace('ё','е')).split())
def take(frame,n,split):
    g=frame.groupby('sentiment').size()
    a=n*g/g.sum(); q=a.astype(int)
    for cid in sorted(g.index,key=lambda i:(-(a[i]-q[i]),i))[:n-int(q.sum())]: q.loc[cid]+=1
    z=frame.groupby('sentiment',group_keys=False).apply(lambda part: part.sample(n=int(q.loc[part.name]),random_state=SEED+(part.name if split=='train' else 100+part.name)),include_groups=False)
    return frame.loc[z.index].sort_values('row_id')
def build(raw,manifest,output):
    assert digest(manifest)==MANIFEST, 'Wrong frozen V2 manifest SHA'
    m=pd.read_csv(manifest,usecols=['row_id','group_id','sentiment','split'])
    m=m[m.split.isin(LIMITS)].copy()
    assert not m.row_id.duplicated().any()
    assert set(m.loc[m.split=='train','group_id']).isdisjoint(set(m.loc[m.split=='validation','group_id']))
    candidate=pd.concat([m[m.split==s].sample(frac=1,random_state=SEED).drop_duplicates('group_id').pipe(take,int(n*1.6),s) for s,n in LIMITS.items()]).sort_values('row_id')
    wanted=set(candidate.row_id)
    with zipfile.ZipFile(raw) as z:
        assert z.namelist()==['merged_sentiment_dataset.csv.gz']
        with z.open(z.namelist()[0]) as f: assert hashlib.file_digest(f,'sha256').hexdigest()==SOURCE
        # The CSV contains multiline quoted fields: csv.reader uses logical rows, not line numbers.
        with z.open(z.namelist()[0]) as f, gzip.GzipFile(fileobj=f) as g, io.TextIOWrapper(g,encoding='utf-8-sig',newline='') as stream:
            rdr=csv.DictReader(stream)
            selected={i:(scrub(row['text']),int(row['sentiment'])) for i,row in enumerate(rdr) if i in wanted}
    assert set(selected)==wanted
    candidate['text']=candidate.row_id.map(lambda i:selected[i][0])
    assert (candidate.sentiment==candidate.row_id.map(lambda i:selected[i][1])).all()
    candidate['clean_key']=candidate.text.map(key)
    candidate=candidate[candidate.clean_key.str.len()>1].drop_duplicates('clean_key',keep=False)
    slices={s:take(candidate[candidate.split==s],n,s) for s,n in LIMITS.items()}
    assert set(slices['train'].clean_key).isdisjoint(slices['validation'].clean_key)
    assert set(slices['train'].group_id).isdisjoint(slices['validation'].group_id)
    meta={'protocol':'SpeechSense V2 quick screening, not final Validation or Test','seed':SEED,'source_gzip_sha256':SOURCE,'frozen_manifest_sha256':MANIFEST,'splits':{}}
    def dump(frame,s):
        result=frame[['text','sentiment']].to_csv(index=False,lineterminator='\n').encode()
        meta['splits'][s]={'sha256':hashlib.sha256(result).hexdigest(),'class_counts':{str(k):int(v) for k,v in frame.sentiment.value_counts().items()},'rows':len(frame),'group_count':frame.group_id.nunique()}
        return result
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
        for s, frame in slices.items(): z.writestr(s+'.csv',dump(frame,s))
        z.writestr('metadata.json',json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2)); print('archive SHA256',digest(output))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('raw','manifest','output'): p.add_argument('--'+x,type=Path,required=True)
    a=p.parse_args()
    build(a.raw,a.manifest,a.output)
