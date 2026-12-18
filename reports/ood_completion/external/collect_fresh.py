"""Public-only corpus collection. No SpeechSense private data or secrets.
Tatoeba CC0 original human text; MASSIVE human-localized voice-assistant utterances.
Stable per-group split and deterministic sample. Never claims real Telegram traffic.
"""
import argparse,bz2,csv,hashlib,io,json,re,tarfile,unicodedata,time,gzip
from pathlib import Path
from urllib.request import Request,urlopen
import collections,subprocess
ROOT='https://downloads.tatoeba.org/exports/per_language'
MASSIVE='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz'
SALT='speechsense-public-ood-v2-2026-12-18'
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
    # New independent public human-written OpenAssistant prompt corpus, Apache-2.0.
    # Do not publish IDs identifying individual authors, only message/group IDs.
    try:
        f=work/'oasst.gz'
        url='https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/694bedfd102490866caa5507d1c93b6c66484367/2023-04-12_oasst_ready.messages.jsonl.gz'
        info.append(fetch(url,f,100_000_000))
        with gzip.open(f,'rt',encoding='utf-8') as stream:
            for line in stream:
                x=json.loads(line)
                if x.get('role')!='prompter' or x.get('lang') not in ('ru','en','de','uk') or x.get('deleted') or not x.get('message_tree_id'):continue
                t=x['text'].strip()
                # Public questions only. Exclude text containing numbers, addresses/handles, links, or emails.
                if not eligible(t) or re.search(r'[0-9@\n]',t):continue
                lang=x['lang']
                if lang=='ru' and len(re.findall(r'[а-яёА-ЯЁ]',t))<3:continue
                if lang!='ru' and re.search(r'[а-яёА-ЯЁ]',t):continue
                allrows.append(row('oasst-'+lang,x['message_id'],'oasst:'+x['message_tree_id'],int(lang!='ru'),'ru_human_prompt' if lang=='ru' else 'foreign_oasst_'+lang,t,'Apache-2.0'))
    except Exception as e:print('SOURCE_FAILED oasst',type(e).__name__,str(e)[:160],flush=True)
    # Real program fragments, not generated snippets. CPython 3.12 stdlib.
    import ast,sysconfig
    for name in ['copy.py', 'difflib.py', 'fnmatch.py', 'glob.py', 'gzip.py', 'ipaddress.py', 'lzma.py', 'pkgutil.py', 'platform.py', 'pprint.py', 'queue.py', 'selectors.py', 'shelve.py', 'socket.py', 'string.py', 'struct.py', 'tempfile.py', 'threading.py', 'types.py', 'uuid.py', 'weakref.py', 'zipfile/__init__.py']:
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
        n={'development':1500,'test':3500}[s] if cat.startswith('ru_') else {'development':600,'test':1500}[s]
        selected+=sorted(rows,key=lambda r:h(SALT+'|sample|'+r['row_id']))[:n]
    assert selected and any(r['label']==0 for r in selected) and any(r['label']==1 for r in selected)
    assert not {r['group_id'] for r in selected if r['split']=='test'}&{r['group_id'] for r in selected if r['split']=='development'}
    out.mkdir(exist_ok=True,parents=True)
    f=out/'external_sample.jsonl'
    with f.open('w') as w:
        for r in selected:w.write(json.dumps(r,ensure_ascii=False)+'\n')
    manifest={'salt':SALT,'sha256':digest(f),'counts':{f'{k[0]}:{k[1]}':v for k,v in collections.Counter((r['category'],r['split']) for r in selected).items()},
      'sources':info,'provenance':'Tatoeba originals in CC0; MASSIVE Amazon copyright CC BY 4.0, human localizations of SLURP; CPython stdlib PSF-2.0. OpenAssistant human-written prompts (Apache-2.0); public texts only; not natural Telegram traffic, no real Russian spam dataset.'}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(manifest,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args();a.work.mkdir(exist_ok=True,parents=True);corpus(a.out,a.work)
