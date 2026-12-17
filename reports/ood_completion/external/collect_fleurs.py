"""Public real Russian read speech: pinned FLEURS CC-BY-4.0 Test (Google).
No redistribution of audio/reference text; deterministic unique utterances."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import pyarrow.parquet as pq
from collect_public import fetch,h
REV='8d6448449ef85cacf10301f85c215be519e08061'
URL=f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/ru_ru/test-00000-of-00001.parquet'
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True);a.work.mkdir(parents=True,exist_ok=True)
f=a.work/'fleurs-ru-test.parquet';source=fetch(URL,f,350_000_000)
pf=pq.ParquetFile(f);print('SCHEMA',pf.schema.names,flush=True)
rows=[];seen=set()
for batch in pf.iter_batches(batch_size=16):
    for x in batch.to_pylist():
        ref=x.get('raw_transcription') or x['transcription'];ident=str(x['id']);audio=x['audio']
        if not ref or not audio.get('bytes') or len(ref.split())<2:continue
        rows.append((h('speechsense-fleurs:'+ident+'|'+str(audio.get('path'))),ident,ref,audio))
selected=[]
for _,i,ref,audio in sorted(rows,key=lambda a:a[0]):
    if i in seen:continue
    data=audio['bytes'];file=a.out/(h(i)[:20]+'.wav');file.write_bytes(data)
    dur=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(file)],text=True))
    if not 0.6<=dur<=25:continue
    seen.add(i);selected.append({'sentence_id':i,'audio_id':file.stem,'reference':ref,'path':'/bench/'+file.name,'seconds':dur,'license':'CC-BY-4.0','attribution_url':'https://huggingface.co/datasets/google/fleurs','audio_sha256':hashlib.sha256(data).hexdigest(),'source':'Google FLEURS ru_ru test','source_revision':REV})
    if len(selected)==18:break
assert len(selected)>=10
(a.out/'fixture.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
(a.out/'source_manifest.json').write_text(json.dumps(source,indent=2))
print('FLEURS_FIXTURE',len(selected),'distinct sentences',flush=True)
