"""GATE A: bounded smoke only. Full training is not authorized by this launcher."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
import hashlib
import shutil
import zipfile
import platform
import importlib.metadata
import numpy as np
from classical_runner import sample
from dataset import splits, verify_splits, EXPECTED_SHA
from transformer_ensemble import load_predictions, tune, tune_weights, save_result

MODELS = {
    "tiny": "cointegrated/rubert-tiny2",
    "rubert": "DeepPavlov/rubert-base-cased",
    "sentiment": "blanchefort/rubert-base-cased-sentiment-rusentiment",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "large": "sberbank-ai/ruRoberta-large",
}
TECHNIQUES = ["weighted","differential","smoothing","clipping","custom_head","mean_pool","mixup","fgm","curriculum","curriculum_historical","multitask","multitask_length","active","back_translation","contextual"]
BASELINE = {"tiny":(64,3e-5,3),"rubert":(16,2e-5,3),"sentiment":(16,2e-5,3),"xlmr":(16,2e-5,3),"large":(8,1e-5,2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data")
    p.add_argument("--out",required=True)
    p.add_argument("--mode",choices=["PREFLIGHT","SMOKE","CLASSICAL","NEURAL","TRANSFORMERS_BASELINE","TRANSFORMERS_ADVANCED","RESUME","EXPORT","FULL","FINAL_EVALUATION"],default="PREFLIGHT")
    p.add_argument("--download-embeddings",action="store_true",help="Allow downloading original pretrained vector files")
    p.add_argument("--private-resume-export",action="store_true",help="Private bundle includes generated training text; never publish")
    p.add_argument("--smoke",action="store_true",help="Compatibility alias for SMOKE")
    a = p.parse_args()
    mode = "SMOKE" if a.smoke else a.mode
    root = Path(a.out).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if mode in ("FULL","FINAL_EVALUATION"):
        raise PermissionError("GATE A/B approval and final protocol required; full mode not accepted yet")
    if mode=="EXPORT":
        target=root.parent/(root.name+("_private_resume.zip" if a.private_resume_export else "_export.zip"))
        exclude={"train.csv","validation.csv","test.csv","ft_train.txt"}
        if not a.private_resume_export:
            exclude.update({"augmentation.csv","augmentation_effective.csv"})
        checksums={}
        with zipfile.ZipFile(target.with_suffix(".tmp"),"w",compression=zipfile.ZIP_STORED) as z:
            for f in sorted(root.rglob("*")):
                if not f.is_file() or f.is_symlink() or f.name in exclude: continue
                if f.suffix not in {".json",".csv",".safetensors",".pt",".pth",".bin",".joblib",".txt",".model",".sha256"}: continue
                if "checkpoint-" in str(f) or "best" in f.parts or f.name in {"model.bin","model.joblib","best.pt","checkpoint.pt"} or f.suffix in {".json",".csv",".sha256"}:
                    rel=str(f.relative_to(root))
                    with f.open("rb") as stream: checksums[rel]=hashlib.file_digest(stream,"sha256").hexdigest()
                    z.write(f,rel)
            z.writestr("export_checksums.json",json.dumps(checksums,indent=2))
        target.with_suffix(".tmp").replace(target)
        print("Export:",target)
        return
    if not a.data: raise ValueError("--data is required")
    (root/"suite_complete.json").unlink(missing_ok=True)
    src = Path(__file__).resolve().parent
    data = str(Path(a.data).resolve())
    parts = splits(data)
    manifest = {"source_sha256":EXPECTED_SHA,"splits":verify_splits(parts),"mode":mode,"data_protocol":"V1","experiment_kind":"Smoke"}
    env={"python":platform.python_version(),"platform":platform.platform(),"disk_free":shutil.disk_usage(root).free}
    for package in ("torch","transformers","datasets","accelerate","numpy","pandas","scikit-learn","optuna"):
        try: env[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: env[package]=None
    (root/"environment.json").write_text(json.dumps(env,indent=2))
    train,val = sample(parts[0],300),sample(parts[1],90)
    expected = val[["row_id","sentiment"]].rename(columns={"sentiment":"label"})
    manifest["smoke_train_ids"] = train.row_id.tolist()
    manifest["smoke_validation_ids"] = val.row_id.tolist()
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    if mode=="PREFLIGHT":
        print(json.dumps(manifest["splits"],indent=2))
        return
    statuses = {}
    def task(name,fn):
        try:
            value = fn()
            statuses[name] = {"status":"PASS"}
            return value
        except Exception as exc:
            statuses[name] = {"status":"FAILED","error":str(exc)}
            traceback.print_exc()
            return None
        finally:
            (root/"suite_status.json").write_text(json.dumps(statuses,indent=2))
    def call(script, args):
        subprocess.run([sys.executable,str(src/script),*args],check=True)
    if mode in ("SMOKE","CLASSICAL","RESUME"):
        task("classical",lambda:call("classical_runner.py",["--data",data,"--out",str(root/"classical"),"--smoke"]))
    if mode in ("SMOKE","NEURAL","RESUME"):
        from neural_runner import EXPERIMENTS
        import os
        import gzip
        import urllib.request
        def embedding(kind):
            var="SPEECHSENSE_"+kind.upper()+"_PATH"
            if os.environ.get(var):
                p=Path(os.environ[var])
                if not p.is_file(): raise FileNotFoundError(p)
                return p
            assets=root.parent/"speechsense_embeddings"
            assets.mkdir(exist_ok=True)
            name="navec_hudlit_v1_12B_500K_300d_100q.tar" if kind=="navec" else "cc.ru.300.bin"
            p=assets/name
            if p.is_file(): return p
            if not a.download_embeddings: raise FileNotFoundError("Set "+var+" or enable --download-embeddings")
            if kind=="fasttext" and shutil.disk_usage(assets).free<15*1024**3:
                raise RuntimeError("Insufficient disk space for original FastText binary")
            url=("https://storage.yandexcloud.net/natasha-navec/packs/"+name if kind=="navec" else "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ru.300.bin.gz")
            download=assets/(name+".download")
            urllib.request.urlretrieve(url,download)
            if kind=="fasttext":
                tmp=p.with_suffix(".tmp")
                with gzip.open(download,"rb") as inp, tmp.open("wb") as out:
                    shutil.copyfileobj(inp,out)
                tmp.replace(p)
                download.unlink()
            else: download.replace(p)
            return p
        def neural(name):
            dest=root/name
            args=["--data",data,"--out",str(dest),"--smoke","--experiment",name]
            kind=EXPERIMENTS[name][1]
            if kind in ("navec","fasttext"): args.extend(["--embedding",str(embedding(kind))])
            if not (dest/"best.pt").exists():
                if not (dest/"checkpoint.pt").exists(): call("neural_runner.py",args+["--stop-after","2"])
                call("neural_runner.py",args+["--resume"])
            call("neural_runner.py",args+["--verify-only"])
            load_predictions([dest/"validation_predictions.csv"],expected)
        for name in EXPERIMENTS:
            task(name,lambda name=name:neural(name))
    if mode in ("CLASSICAL","NEURAL"):
        if any(s["status"]!="PASS" for s in statuses.values()): raise SystemExit(1)
        return
    from huggingface_hub import HfApi
    api=HfApi()
    revfile=root/"model_revisions.json"
    revisions=json.loads(revfile.read_text()) if revfile.exists() else {}
    def revision(model):
        if model not in revisions:
            revisions[model]=api.model_info(MODELS[model]).sha
            if not revisions[model]: raise ValueError("Missing model commit SHA")
            revfile.write_text(json.dumps(revisions,indent=2))
        return revisions[model]
    def run(model,tech="baseline",seed=42,extra=(),variant=""):
        dest=root/f"{model}_{tech}_{seed}{variant}"
        _,lr,epochs=BASELINE[model] if tech=="baseline" else (16,2e-5,2)
        batch=2 if model=="large" else (4 if model in ("rubert","sentiment","xlmr") else 8)
        args=["--data",data,"--out",str(dest),"--model",model,"--technique",tech,"--seed",str(seed),"--revision",revision(model),"--smoke","--batch",str(batch),"--learning-rate",str(lr),"--epochs",str(epochs),*extra]
        if not (dest/"complete.json").exists():
            if tech not in ("active","curriculum_historical") and not (dest/"paused.json").exists():
                call("transformer_runner.py",args+["--pause-after","2"])
            call("transformer_runner.py",args)
        call("transformer_runner.py",args+["--verify-only"])
        load_predictions([dest/"validation_predictions.csv"],expected)
        return dest,args
    def score(d):
        return json.loads((d[0]/"validation_metrics.json").read_text())["macro_f1"]
    def ensemble(name, members, thresholds=False, weighted=False):
        paths=[str(d[0]/"validation_predictions.csv") for d in members]
        ref,stack=load_predictions(paths,expected)
        weights=tune_weights(stack,ref.label) if weighted else [1/len(stack)]*len(stack)
        probs=np.tensordot(weights,stack,axes=1)
        t=tune(probs,ref.label) if thresholds else (0.,0.,0.)
        report=save_result(root/name,"validation",ref,probs,t,paths,weights)
        if name.startswith("seed_ensemble"):
            values=[score(d) for d in members]
            report.update(individual_macro_f1=values,mean_macro_f1=float(np.mean(values)),std_macro_f1=float(np.std(values,ddof=1)))
            (root/name/"validation_metrics.json").write_text(json.dumps(report,indent=2))
        return report
    baselines={}
    for m in MODELS:
        value=task("baseline_"+m,lambda m=m:run(m))
        if value is not None: baselines[m]=value
    if mode!="TRANSFORMERS_BASELINE" and len(baselines)==len(MODELS):
        ranked=sorted(baselines,key=lambda m:score(baselines[m]),reverse=True)
        best=ranked[0]
        if len(ranked)>=3:
            members=[baselines[m] for m in ranked[:3]]
            task("top3",lambda:ensemble("top3",members))
            task("top3_weighted",lambda:ensemble("top3_weighted",members,weighted=True))
        else:
            statuses["top3"]={"status":"BLOCKED","error":"Fewer than three successful baselines"}
        task("thresholds",lambda:ensemble("thresholds",[baselines[best]],thresholds=True))
        seeds={42:baselines[best]}
        for seed in (43,44):
            value=task(f"seed_{seed}",lambda seed=seed:run(best,seed=seed))
            if value is not None: seeds[seed]=value
        if len(seeds)==3: task("seed_ensemble",lambda:ensemble("seed_ensemble",[seeds[k] for k in (42,43,44)]))
        else: statuses["seed_ensemble"]={"status":"BLOCKED","error":"Missing seed member"}
        historical={}
        for seed in (42,1337,2024):
            value=task(f"historical_seed_{seed}",lambda seed=seed:run(best,seed=seed,extra=["--epochs","1","--learning-rate","2e-5"],variant="_historical_seed"))
            if value is not None: historical[seed]=value
        if len(historical)==3: task("seed_ensemble_historical",lambda:ensemble("seed_ensemble_historical",[historical[k] for k in (42,1337,2024)]))
        else: statuses["seed_ensemble_historical"]={"status":"BLOCKED","error":"Missing seed member"}
        def distill():
            teacher,args=baselines[best]
            call("transformer_runner.py",args+["--teacher-only"])
            return run("tiny","distillation",extra=["--teacher-logits",str(teacher/"teacher_logits.csv")])
        task("distillation",distill)
        advanced={}
        for tech in TECHNIQUES:
            value=task(tech,lambda tech=tech:run(best,tech))
            if value is not None: advanced[tech]=value
        if all(t in advanced for t in ("back_translation","contextual")):
            extra=["--augmentation-files",*(str(advanced[t][0]/"augmentation_effective.csv") for t in ("back_translation","contextual"))]
            augmented={}
            for m in ranked[:3]:
                value=task("augmented_weighted_"+m,lambda m=m:run(m,"augmented_weighted",extra=extra))
                if value is not None: augmented[m]=value
            if len(augmented)==3:
                members=[augmented[m] for m in ranked[:3]]
                task("top3_augmented",lambda:ensemble("top3_augmented",members))
                task("top3_augmented_weighted",lambda:ensemble("top3_augmented_weighted",members,weighted=True))
            else: statuses["top3_augmented"]={"status":"BLOCKED","error":"Missing augmented member"}
        else: statuses["top3_augmented"]={"status":"BLOCKED","error":"Both augmentation experiments required"}
    if mode!="TRANSFORMERS_BASELINE" and len(baselines)!=len(MODELS):
        statuses["advanced"]={"status":"BLOCKED","error":"All five baselines must pass before selection"}
    (root/"suite_status.json").write_text(json.dumps(statuses,indent=2))
    if not statuses or any(s["status"]!="PASS" for s in statuses.values()):
        raise SystemExit(1)
    (root/"suite_complete.json").write_text(json.dumps({"mode":mode,"status":"PASS","note":"Transformer smoke does not authorize full training"},indent=2))


if __name__=="__main__":
    main()
