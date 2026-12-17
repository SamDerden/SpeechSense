"""Run real Tatoeba speech in the exact target image, with the verified Whisper CT2 bundle.
No private user records; only licensed source sentence IDs and aggregate error metrics.
"""
import argparse,json,os,time,resource,re,sys
from pathlib import Path
from server.app import load_asr
def words(t):return re.findall(r'[а-яёa-z0-9]+',t.lower().replace('ё','е'))
def edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        next=[i]
        for j,y in enumerate(b,1):next.append(min(row[j]+1,next[-1]+1,row[j-1]+(x!=y)))
        row=next
    return row[-1]
p=argparse.ArgumentParser()
for arg in ('model','sha','source-sha','fixture','out'):p.add_argument('--'+arg,required=True)
a=p.parse_args()
os.environ.update(SPEECHSENSE_ASR_DIR=a.model,SPEECHSENSE_ASR_MANIFEST_SHA256=a.sha,
                  SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256=a.source_sha,SPEECHSENSE_ASR_BACKEND='ct2-int8')
start=time.monotonic();recognize=load_asr();load=time.monotonic()-start;assert recognize is not None
rows=[]
for item in json.loads(Path(a.fixture).read_text()):
    t=time.monotonic();pred=recognize(item['path']);elapsed=time.monotonic()-t
    ref=words(item['reference'])
    rows.append({**{k:v for k,v in item.items() if k not in ('path','reference')},'elapsed_seconds':elapsed,'reference_words':len(ref),'word_errors':edit(ref,words(pred)),'empty':not bool(pred.strip())})
r={'scope':'real licensed human read speech; corpus identified per record; not spontaneous or Telegram',
   'model_sha':a.sha,'source_sha':a.source_sha,'n':len(rows),'empty':sum(x['empty'] for x in rows),'load_seconds':load,
   'micro_wer':sum(x['word_errors'] for x in rows)/sum(x['reference_words'] for x in rows),
   'rtf':sum(x['elapsed_seconds'] for x in rows)/sum(x['seconds'] for x in rows),'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
source_manifest=Path(a.fixture).with_name('source_manifest.json')
if source_manifest.is_file():r['data_manifest']=json.loads(source_manifest.read_text())
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'asr_real_summary.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
(out/'asr_real_public_per_record.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
print('REAL_ASR_SUMMARY',json.dumps(r),flush=True)
