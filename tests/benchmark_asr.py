"""Bounded same-input comparison of the original and quantized Whisper.

Run with a verified source bundle, converted bundle and synthetic speech only.
No downloads, training, or user content.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import re


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        next_row=[i]
        for j,y in enumerate(b,1):
            next_row.append(min(row[j]+1,next_row[-1]+1,row[j-1]+(x!=y)))
        row=next_row
    return row[-1]


def words(text):
    return re.findall(r"[а-яёa-z0-9]+",text.lower())


def worker(args):
    from server.app import load_asr
    os.environ.update(SPEECHSENSE_ASR_DIR=args.model,
        SPEECHSENSE_ASR_MANIFEST_SHA256=args.sha,
        SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256=args.source_sha,
        SPEECHSENSE_ASR_BACKEND=args.backend)
    start=time.monotonic()
    asr=load_asr()
    assert asr is not None
    load=time.monotonic()-start
    rows=[]
    for item in json.loads(Path(args.fixture).read_text()):
        start=time.monotonic()
        result=asr(item["path"])
        seconds=time.monotonic()-start
        assert result.strip()
        ref=words(item["reference"])
        rows.append({"seconds":seconds,"audio_seconds":item["seconds"],
            "wer":edit_distance(ref,words(result))/len(ref),"words":len(words(result))})
    print("BENCH_JSON",json.dumps({"backend":args.backend,"load_seconds":load,
        "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        "rows":rows},sort_keys=True),flush=True)


def run(args):
    fixture=Path(args.fixture)
    if not fixture.is_file():
        raise ValueError("Synthetic fixture manifest required")
    results={}
    for backend,path,sha in (("hf",args.source,args.source_sha),("ct2-int8",args.optimized,args.optimized_sha)):
        completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),
            "--worker","--backend",backend,"--model",path,"--sha",sha,
            "--source-sha",args.source_sha,"--fixture",str(fixture)],
            text=True,capture_output=True,timeout=240,check=True)
        line=next(l for l in completed.stdout.splitlines() if l.startswith("BENCH_JSON "))
        results[backend]=json.loads(line[len("BENCH_JSON "):])
    old,new=results["hf"],results["ct2-int8"]
    original=sum(x["seconds"] for x in old["rows"])
    optimized=sum(x["seconds"] for x in new["rows"])
    wer_old=sum(x["wer"] for x in old["rows"])/len(old["rows"])
    wer_new=sum(x["wer"] for x in new["rows"])/len(new["rows"])
    verdict={"speedup":original/optimized,"memory_reduction":1-new["peak_rss_mib"]/old["peak_rss_mib"],
        "wer_delta":wer_new-wer_old,"results":results}
    print("ASR_CPU_BENCHMARK",json.dumps(verdict,sort_keys=True),flush=True)
    assert verdict["speedup"]>=1.2 and verdict["memory_reduction"]>=.15 and verdict["wer_delta"]<=.15, verdict


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",action="store_true")
    for key in ("backend","model","sha","source-sha","fixture","source","optimized","optimized-sha"):
        p.add_argument("--"+key)
    args=p.parse_args()
    (worker if args.worker else run)(args)
