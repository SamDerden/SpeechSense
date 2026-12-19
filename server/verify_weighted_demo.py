"""Private-only diagnostic; reads no dataset, accepts generated synthetic WAVs."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import math
import argparse,hashlib,time,json,os,resource,statistics
from fastapi.testclient import TestClient
from server.app import create_app,load_asr,Runtime
from server.demo_app import demo_voice_guard,load_demo_ood
from server.weighted import load_config,load_runtime,load_member,MEMBERS,VERSION,WEIGHTS
CASES=(
 ('negative-short','Не понравилось','negative'),
 ('negative-short-asr','не понравилось.','negative'),
 ('negative-product','Мне не понравился товар.','negative'),
 ('negative-delivery','Мне очень не понравилась доставка.','negative'),
 ('negative-strong','Ужасный товар, больше никогда не куплю!','negative'),
 ('positive','Отличный товар, всем рекомендую!','positive'),
 ('neutral','Доставили сегодня утром','neutral'),
 ('ood-code','def f(x): return x**2','ood'),
 ('ood-meeting','Встреча в три часа','ood'),
 ('ood-count','1 2 3 4','ood'),
)
def elapsed(st):return round((time.perf_counter()-st)*1000,3)
def memory():
 values={'process_peak_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)}
 for k in ('peak','current','max'):
  p=Path('/sys/fs/cgroup')/('memory.'+k)
  if p.is_file(): values['cgroup_'+k]=p.read_text().strip()
 return values
def emit(x):print(json.dumps(x,ensure_ascii=False),flush=True)
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--config',required=True)
 a.add_argument('--sha',required=True)
 a.add_argument('--synthetic-wav',action='append',default=[],metavar='CASE=/path/fixture.wav')
 args=a.parse_args()
 rows=load_config(args.config,args.sha)
 st=time.perf_counter(); ens=load_runtime(args.config,args.sha); emit(dict(stage='ensemble_load',elapsed_ms=elapsed(st),**memory()))
 wav={}
 valid_ids={row[0] for row in CASES}
 for item in args.synthetic_wav:
  key,file=item.split('=',1);p=Path(file)
  if key not in valid_ids or key in wav or p.is_symlink() or p.suffix.lower()!='.wav' or not p.is_file() or not 44<p.stat().st_size<5_000_000:
   raise ValueError('invalid synthetic clip')
  wav[key]=p.read_bytes()
 if len(wav)<3: raise ValueError('need at least three reviewed synthetic WAVs to verify the audio pipeline')
 st=time.perf_counter();asr=load_asr(demo_repeat_guard=True);emit(dict(stage='whisper_load',elapsed_ms=elapsed(st),**memory()));assert asr is not None
 asrstats=[]
 def timed(path):
  start=time.perf_counter()
  try:return asr(path)
  finally:asrstats.append(elapsed(start))
 # Keep only the single deployed worker's model set loaded while benchmarking.
 with TestClient(create_app(runtime=replace(ens,asr=timed),voice_guard=demo_voice_guard)) as api:
  for key,text,expected in CASES:
   st=time.perf_counter();r=api.post('/v1/predict/text',json={'text':text});t=elapsed(st);z=r.json()
   emit(dict(stage='text',case=key,expected=expected,http=r.status_code,actual=z['sentiment'] or z['status'],prob=z['probabilities'],elapsed_ms=t,**memory()))
   if key not in wav:continue
   st=time.perf_counter();payload=wav[key]; r=api.post('/v1/predict/audio',files={'file':('fixture.wav',payload,'audio/wav')});t=elapsed(st);z=r.json()
   emit(dict(stage='audio',case=key,expected=expected,http=r.status_code,transcript=z['text'],actual=z['sentiment'] or z['status'],prob=z['probabilities'],elapsed_ms=t,asr_ms=asrstats[-1] if asrstats else None,wav_sha256=hashlib.sha256(payload).hexdigest(),**memory()))
if __name__=='__main__':main()
