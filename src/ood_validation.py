"""Private, offline verification of a frozen portable OOD artifact.

Run in the target image with private inputs mounted read-only. Never print input
texts/vocabulary; keep result files private. A parity check is not a quality test.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score)

from src.ood_portable import PortableOOD
from src.ood_policy_v2 import clean_text, candidate_reason


def sha(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def wilson(success,total):
    if not total:
        return None
    z=1.959963984540054
    p=success/total
    den=1+z*z/total
    mid=(p+z*z/(2*total))/den
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [float(max(0,mid-half)),float(min(1,mid+half))]


def measure(artifact,texts,reference=None):
    if not texts:
        raise ValueError("No validation rows")
    batch_start=time.perf_counter()
    probabilities=[]
    for i in range(0,len(texts),512):
        probabilities.extend(artifact.predict_proba(texts[i:i+512])[:,1])
    p=np.asarray(probabilities)
    batch_seconds=time.perf_counter()-batch_start
    t=time.perf_counter()
    if artifact.policy=="candidate_v2":
        decisions=np.asarray([int(candidate_reason(x,float(q),artifact.vocabulary,artifact.threshold) is not None)
                              for x,q in zip(texts,p)])
    else:
        decisions=(p>artifact.threshold).astype(int)
    rules_seconds=time.perf_counter()-t
    result={"rows":len(texts),"batch_inference_seconds":batch_seconds,
            "batch_rules_seconds":rules_seconds,"batch_throughput_rows_per_second":len(texts)/max(batch_seconds+rules_seconds,1e-9)}
    if reference is not None:
        rp,rd=reference
        error=float(np.max(np.abs(p-rp)))
        matches=bool(np.array_equal(decisions,rd))
        result["parity"]={"max_abs_probability_error":error,"decisions_equal":matches,
                          "pass":error<1e-10 and matches}
    sample=texts[:min(len(texts),128)]
    times=[]
    start=time.perf_counter()
    for x in sample:
        t=time.perf_counter()
        artifact.reason(x)
        times.append((time.perf_counter()-t)*1000)
    result["single_latency_ms"]=dict(zip(("p50","p95","p99"),map(float,np.percentile(times,[50,95,99]))))
    result["single_throughput_rows_per_second"]=len(sample)/max(time.perf_counter()-start,1e-9)
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel=list(pool.map(artifact.reason,sample))
    result["parallel_8_seconds"]=time.perf_counter()-start
    result["parallel_equal"]=parallel==[artifact.reason(x) for x in sample]
    result["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result,p,decisions


def evaluation(y,p,d):
    y=np.asarray(y,dtype=int)
    if set(y)!={0,1}:
        raise ValueError("Both ID and OOD required")
    tn,fp,fn,tp=map(int,confusion_matrix(y,d,labels=[0,1]).ravel())
    return {"n":len(y),"confusion_matrix":[[tn,fp],[fn,tp]],
            "accuracy":float(accuracy_score(y,d)),"macro_f1":float(f1_score(y,d,average="macro")),
            "ood_precision":float(precision_score(y,d,zero_division=0)),
            "ood_recall":float(recall_score(y,d,zero_division=0)),
            "ood_f1":float(f1_score(y,d,zero_division=0)),
            "false_reject_rate":fp/(tn+fp),"false_accept_rate":fn/(tp+fn),
            "false_reject_wilson_95":wilson(fp,tn+fp),
            "ood_recall_wilson_95":wilson(tp,tp+fn),
            "ood_precision_wilson_95":wilson(tp,tp+fp),
            "roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1]))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",required=True)
    parser.add_argument("--artifact-sha",required=True)
    parser.add_argument("--input",required=True,help="Private CSV with text, reference_probability, reference_decision")
    parser.add_argument("--input-sha",required=True)
    parser.add_argument("--output",required=True,help="New private aggregate result JSON")
    args=parser.parse_args()
    if sha(args.input)!=args.input_sha:
        raise ValueError("Validation input checksum mismatch")
    if Path(args.output).exists():
        raise FileExistsError("Do not overwrite an existing verification result")
    t=time.perf_counter()
    artifact=PortableOOD.load(args.artifact,args.artifact_sha)
    load_seconds=time.perf_counter()-t
    with open(args.input,encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    if not rows or not {"text","reference_probability","reference_decision"}<=rows[0].keys():
        raise ValueError("Missing parity CSV columns")
    texts=[clean_text(r["text"]) for r in rows]
    if not all(texts):
        raise ValueError("Parity rows must be nonempty after cleaning")
    rp=np.asarray([float(r["reference_probability"]) for r in rows])
    rd=np.asarray([int(r["reference_decision"]) for r in rows])
    if not np.isfinite(rp).all() or not ((rp>=0)&(rp<=1)).all() or not set(rd)<={0,1}:
        raise ValueError("Invalid reference probabilities or decisions")
    result,p,d=measure(artifact,texts,(rp,rd))
    result.update({"artifact_sha256":args.artifact_sha,"input_sha256":args.input_sha,"model_load_seconds":load_seconds,
                   "policy":artifact.policy,"threshold":artifact.threshold,
                   "production_eligible":artifact.production_eligible,
                   "scope":"frozen_parity_not_independent_quality",
                   "versions":{"python":platform.python_version(),"numpy":np.__version__,
                               "scipy":scipy.__version__,"sklearn":sklearn.__version__}})
    fd=os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,allow_nan=False))
    if not result["parity"]["pass"] or not result["parallel_equal"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
