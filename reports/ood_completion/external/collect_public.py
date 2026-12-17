"""Public-only corpus collection. No SpeechSense private data or secrets.
Tatoeba CC0 original human text; MASSIVE human-localized voice-assistant utterances.
Stable per-group split and deterministic sample. Never claims real Telegram traffic.
"""
import argparse,bz2,csv,hashlib,io,json,re,tarfile,unicodedata,time
from pathlib import Path
from urllib.request import Request,urlopen
import collections,subprocess
ROOT='https://downloads.tatoeba.org/exports/per_language'
MASSIVE='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz'
SALT='speechsense-public-ood-v1-2026-12-17'
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fetch(url,dest,max_bytes):
    dest=Path(dest)
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers={'User-Agent':'SpeechSense academic evaluation/1.0'}),timeout=45) as r, dest.open('wb') as f:
                count=0
                while b:=r.read(1<<20):
                    count+=len(b)
                    if count>max_bytes:raise ValueError('download size limit')
                    f.write(b)
            if dest.stat().st_size==0:raise ValueError('empty download')
            return {'url':url,'sha256':digest(dest),'bytes':dest.stat().st_size}
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)
def key(s):return re.sub(r'[^\w]+','',unicodedata.normalize('NFKC',s).casefold().replace('ё','е'))
def eligible(t):
    return 2<=len(t)<=240 and bool(re.search(r'[^\W\d_]',t)) and not re.search(r'https?://|\S+@\S+|\d[\d ()+-]{7,}\d',t)
def split(group):return 'development' if int(h(SALT+'|split|'+group)[:8],16)%10<4 else 'test'
def row(source,id,group,label,category,t,license):
    return dict(row_id=f'{source}:{id}',source=source,group_id=group,label=label,category=category,
                split=split(group),synthetic=False,asr_corruption=False,text=t,license=license)
def tatoeba(work,lang,source_info):
    a=work/f'{lang}_cc0.bz2'; b=work/f'{lang}_base.bz2'
    source_info.extend([fetch(f'{ROOT}/{lang}/{lang}_sentences_CC0.tsv.bz2',a,60_000_000),
                        fetch(f'{ROOT}/{lang}/{lang}_sentences_base.tsv.bz2',b,60_000_000)])
    original=set()
    with bz2.open(b,'rt',encoding='utf-8') as f:
        for line in f:
            p=line.rstrip('\n').split('\t')
            if len(p)>=2 and p[-1]=='0':original.add(p[0])
    rows=[]
    with bz2.open(a,'rt',encoding='utf-8') as f:
        for line in f:
            p=line.rstrip('\n').split('\t')
            if len(p)<3 or p[0] not in original or p[1]!=lang:continue
            t=p[2].strip()
            if eligible(t):
                rows.append(row(f'tatoeba-{lang}',p[0],f'tatoeba:{p[0]}',int(lang!='rus'),
                     ('ru_short' if len(t)<=30 else 'ru_long') if lang=='rus' else f'foreign_{lang}',t,'CC0-1.0'))
    assert rows,lang
    return rows
def corpus(out,work):
    info=[];allrows=[]
    for lang in ['rus','eng','deu','ukr']:
        try:allrows.extend(tatoeba(work,lang,info))
        except Exception as e: print('SOURCE_FAILED',lang,type(e).__name__,str(e)[:160],flush=True)
    # MASSIVE is a human-localized corpus, not spontaneous Russian chat.
    try:
        tar=work/'massive.tar.gz';info.append(fetch(MASSIVE,tar,250_000_000))
        with tarfile.open(tar) as tf:
            for loc in ['ru-RU','en-US']:
                member=next(m for m in tf.getmembers() if m.isfile() and m.name.endswith('/'+loc+'.jsonl'))
                with tf.extractfile(member) as f:
                    for l in f:
                        x=json.loads(l);t=x['utt'].strip();i=str(x['id'])
                        if eligible(t):allrows.append(row('massive-'+loc,i,'massive:'+i,int(loc!='ru-RU'),'ru_voice_intent' if loc=='ru-RU' else 'foreign_intent',t,'CC-BY-4.0'))
    except Exception as e:print('SOURCE_FAILED massive',type(e).__name__,str(e)[:160],flush=True)
    # Real program fragments, not generated snippets. CPython 3.12 stdlib.
    import ast,sysconfig
    for name in ['pathlib.py','argparse.py','dataclasses.py','functools.py','inspect.py','statistics.py','collections/__init__.py','logging/__init__.py','json/decoder.py','csv.py','typing.py','urllib/parse.py','textwrap.py','random.py','heapq.py','shlex.py','traceback.py','decimal.py','fractions.py','contextlib.py']:
        file=Path(sysconfig.get_path('stdlib'))/name
        if not file.is_file():continue
        txt=file.read_text();info.append({'url':'CPython stdlib:'+name,'sha256':digest(file)})
        lines=txt.splitlines()
        for node in ast.walk(ast.parse(txt)):
            if not isinstance(node,(ast.Assign,ast.AugAssign,ast.Return,ast.If,ast.For,ast.While,ast.Import,ast.ImportFrom,ast.Expr)):continue
            t=ast.get_source_segment(txt,node)
            if t and 8<=len(t)<=180 and '\n' not in t and eligible(t) and re.search(r'[=():\[\]{}.]',t) and not re.search('[а-яёА-ЯЁ]',t):
                if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant):continue
                allrows.append(row('cpython',name+':'+str(node.lineno),'cpython:'+name,1,'real_code',t,'PSF-2.0'))
    # Deduplicate normalized text across all sources before any sampling.
    seen=set();groups=collections.defaultdict(list)
    for r in sorted(allrows,key=lambda r:h(SALT+'|dedup|'+r['row_id'])):
        k=key(r['text'])
        if not k or k in seen:continue
        seen.add(k);groups[(r['category'],r['split'])].append(r)
    selected=[]
    for (cat,s),rows in sorted(groups.items()):
        n={'development':350,'test':900}[s] if cat.startswith('ru_') else {'development':160,'test':400}[s]
        selected+=sorted(rows,key=lambda r:h(SALT+'|sample|'+r['row_id']))[:n]
    assert selected and any(r['label']==0 for r in selected) and any(r['label']==1 for r in selected)
    assert not {r['group_id'] for r in selected if r['split']=='test'}&{r['group_id'] for r in selected if r['split']=='development'}
    out.mkdir(exist_ok=True,parents=True)
    f=out/'external_sample.jsonl'
    with f.open('w') as w:
        for r in selected:w.write(json.dumps(r,ensure_ascii=False)+'\n')
    manifest={'salt':SALT,'sha256':digest(f),'counts':{f'{k[0]}:{k[1]}':v for k,v in collections.Counter((r['category'],r['split']) for r in selected).items()},
      'sources':info,'provenance':'Tatoeba originals in CC0; MASSIVE Amazon copyright CC BY 4.0, human localizations of SLURP; CPython stdlib PSF-2.0. Public texts only; not natural Telegram traffic, no real Russian spam dataset.'}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(manifest,ensure_ascii=False),flush=True)
def audio(out,work):
    out.mkdir(exist_ok=True,parents=True);info=[]
    cc=work/'rus_full.bz2'; aud=work/'rus_audio.bz2'
    info.append(fetch(f'{ROOT}/rus/rus_sentences.tsv.bz2',cc,60_000_000))
    info.append(fetch(f'{ROOT}/rus/rus_sentences_with_audio.tsv.bz2',aud,10_000_000))
    sentences={}
    with bz2.open(cc,'rt',encoding='utf-8') as f:
        for l in f:
            p=l.rstrip('\n').split('\t')
            if len(p)>=3 and p[1]=='rus' and eligible(p[2]) and 2<=len(p[2].split())<=18:sentences[p[0]]=p[2]
    choices=[]; license_counts=collections.Counter(); matched=0
    with bz2.open(aud,'rt',encoding='utf-8') as f:
        for l in f:
            p=l.rstrip('\n').split('\t')
            if len(p)>=4:license_counts[p[3]]+=1
            if len(p)>=4 and p[0] in sentences:matched+=1
            if len(p)>=5 and p[0] in sentences and (re.search(r'CC[ -]?(BY|0)',p[3],re.I) or re.search(r'creativecommons\.org/(?:licenses/by/|publicdomain/zero/)',p[3],re.I)) and not re.search(r'ND|NC',p[3],re.I):
                choices.append(p[:5])
    print('AUDIO_ELIGIBLE',len(choices),'matched',matched,'license_counts',dict(license_counts),flush=True)
    rows=[];speakers=collections.Counter();used=set();failures=collections.Counter()
    for i,a,user,license,attribution in sorted(choices,key=lambda p:h(SALT+'|audio|'+p[0]+'|'+p[1])):
        if i in used or speakers[user]>=3:continue
        path=out/f'{a}.mp3'
        try:
            source=fetch(f'https://tatoeba.org/audio/download/{a}',path,4_000_000)
            duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(path)],text=True))
            if not 0.6<=duration<=18:continue
        except Exception as e:
            failures[type(e).__name__]+=1
            continue
        speakers[user]+=1;used.add(i)
        rows.append({'sentence_id':i,'audio_id':a,'reference':sentences[i],'path':f'/bench/{a}.mp3','seconds':duration,
            'license':license,'attribution_url':attribution,'audio_sha256':source['sha256']})
        if len(rows)>=18:break
    if len(rows)<5:raise RuntimeError(f'Insufficient license-verified real speech recordings: {len(rows)}; failures {dict(failures)}')
    (out/'fixture.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print('REAL_AUDIO_FIXTURE',len(rows),'groups',len(speakers),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['corpus','audio']);p.add_argument('--out',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args();a.work.mkdir(exist_ok=True,parents=True);(corpus if a.mode=='corpus' else audio)(a.out,a.work)
