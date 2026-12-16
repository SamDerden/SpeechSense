"""Guarded full V2 training and historical bounded smoke orchestration."""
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
import os
import tempfile
import stat
from pathlib import PurePosixPath
import numpy as np
from classical_runner import sample
from dataset import splits, verify_splits, EXPECTED_SHA, data_protocol, protocol_fields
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


RESUME_FORMAT = 1
PRIVATE_TEXT_FILES = {"augmentation.csv", "augmentation_effective.csv", "error_analysis.json"}
SAFE_RESULT_FILES = {
    "manifest.json", "environment.json", "model_revisions.json", "suite_status.json", "suite_complete.json", "suite_task_results.json",
    "experiment_matrix.json", "selection.json", "distillation_comparison.json", "frozen_decision.json", "evaluation_lock.json",
    "config.json", "complete.json", "paused.json", "reload_verified.json", "augmentation_usage.json",
    "resources.json", "parameter_report.json", "history.json", "decision_policy.json", "validation_metrics.json",
    "validation_predictions.csv", "test_metrics.json", "test_predictions.csv", "effective_train_ids.csv",
    "active_initial.csv", "active_selection.csv", "active_uncertainty.csv",
    "curriculum_round1_ids.csv", "curriculum_round2_ids.csv", "teacher_logits.csv",
    "train_oof_predictions.csv", "oof_manifest.json", "vocab.json", "augmentation.sha256",
    "model.bin", "model.joblib", "best.pt", "checkpoint.pt",
}
MODEL_SUFFIXES = {".json", ".safetensors", ".pt", ".pth", ".bin", ".txt", ".model", ".sha256"}


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_revision():
    root=Path(__file__).resolve().parents[1]
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    if subprocess.run(["git","diff","--quiet","HEAD","--","src","requirements-kaggle.txt"],cwd=root).returncode:
        raise ValueError("Uncommitted experiment code: commit before export or resume")
    return revision


def allowed_bundle_file(rel, private):
    path=PurePosixPath(rel)
    if not rel or "\\" in rel or path.is_absolute() or any(x in ("", ".", "..") for x in rel.split("/")):
        return False
    if path.name in PRIVATE_TEXT_FILES:
        return private
    if path.name in SAFE_RESULT_FILES:
        return True
    if "best" in path.parts or any(x.startswith("checkpoint-") for x in path.parts):
        return path.suffix in MODEL_SUFFIXES
    return False


def export_bundle(root, private=False):
    """Private storage only. Non-resume exports exclude generated training text."""
    root=Path(root).resolve()
    manifest=json.loads((root/"manifest.json").read_text())
    if manifest.get("source_sha256")!=EXPECTED_SHA or manifest.get("data_protocol")!=data_protocol():
        raise ValueError("Missing or incompatible suite manifest")
    if manifest.get("ci_ephemeral"):
        raise ValueError("Ephemeral CI results cannot be resumed or exported as models")
    if not manifest.get("code_revision"):
        raise ValueError("Legacy suite manifest lacks a pinned code revision")
    if manifest["code_revision"]!=code_revision():
        raise ValueError("Export requires the original experiment revision")
    checksums={}
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=root.parent,prefix=".speechsense-",suffix=".zip",delete=False) as handle:
            tmp=Path(handle.name)
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
            for f in sorted(root.rglob("*")):
                if not f.is_file() or f.is_symlink(): continue
                rel=f.relative_to(root).as_posix()
                if not allowed_bundle_file(rel,private): continue
                checksums[rel]=file_sha(f)
                z.write(f,rel)
            if "manifest.json" not in checksums: raise ValueError("Suite manifest was not exported")
            z.writestr("export_checksums.json",json.dumps(checksums,sort_keys=True,indent=2))
            z.writestr("resume_bundle.json",json.dumps({"format_version":RESUME_FORMAT,"private_resume":private,"source_sha256":EXPECTED_SHA,"data_protocol":data_protocol(),"code_revision":manifest["code_revision"]},sort_keys=True))
        digest=file_sha(tmp)
        target=root.parent/(root.name+("_private_resume_" if private else "_export_")+digest[:12]+".zip")
        if target.exists():
            if file_sha(target)!=digest: raise ValueError("Export name collision")
            tmp.unlink()
        else:
            tmp.replace(target)
        print("Export:",target,"SHA-256:",digest,flush=True)
        return target,digest
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)


def import_bundle(bundle, expected_sha, root, expected_revision):
    """Only import an owner's trusted private bundle, never arbitrary pickles."""
    bundle,root=Path(bundle).resolve(),Path(root).resolve()
    if not expected_sha or len(expected_sha)!=64 or file_sha(bundle)!=expected_sha.lower():
        raise ValueError("Trusted resume bundle SHA-256 mismatch")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Resume destination must be empty")
    root.parent.mkdir(parents=True,exist_ok=True)
    metadata_files={"resume_bundle.json","export_checksums.json"}
    with zipfile.ZipFile(bundle) as z:
        entries=z.infolist()
        names=[i.filename for i in entries]
        if len(entries)>100000 or len(names)!=len(set(names)) or not metadata_files.issubset(names):
            raise ValueError("Invalid bundle index")
        for i in entries:
            if i.is_dir() or stat.S_ISLNK(i.external_attr>>16):
                raise ValueError("Unsafe bundle entry")
            if i.filename not in metadata_files and not allowed_bundle_file(i.filename,True):
                raise ValueError("Unsafe or unexpected bundle path")
        if any(z.getinfo(n).file_size>20*1024**2 for n in metadata_files):
            raise ValueError("Oversized bundle index")
        info=json.loads(z.read("resume_bundle.json"))
        if info!={"format_version":RESUME_FORMAT,"private_resume":True,"source_sha256":EXPECTED_SHA,"data_protocol":data_protocol(),"code_revision":expected_revision}:
            raise ValueError("Incompatible or non-private resume bundle")
        hashes=json.loads(z.read("export_checksums.json"))
        if not isinstance(hashes,dict) or set(hashes)!=set(names)-metadata_files or "manifest.json" not in hashes:
            raise ValueError("Incomplete bundle checksums")
        if sum(i.file_size for i in entries)>shutil.disk_usage(root.parent).free-512*1024**2:
            raise ValueError("Insufficient disk space for verified resume bundle")
        with tempfile.TemporaryDirectory(dir=root.parent,prefix=".speechsense-import-") as work:
            stage=Path(work)/"payload"
            stage.mkdir()
            for name,digest in hashes.items():
                target=stage/name
                if not target.resolve().is_relative_to(stage): raise ValueError("Bundle path escapes destination")
                target.parent.mkdir(parents=True,exist_ok=True)
                h=hashlib.sha256()
                with z.open(name) as src,target.open("xb") as dst:
                    while chunk:=src.read(1024*1024):
                        h.update(chunk)
                        dst.write(chunk)
                if h.hexdigest()!=digest: raise ValueError("Artifact checksum mismatch: "+name)
            manifest=json.loads((stage/"manifest.json").read_text())
            if manifest.get("source_sha256")!=EXPECTED_SHA or manifest.get("data_protocol")!=data_protocol() or manifest.get("code_revision")!=expected_revision or manifest.get("ci_ephemeral"):
                raise ValueError("Incompatible imported suite manifest")
            if root.exists(): root.rmdir()
            stage.replace(root)
    print("Private bundle restored:",root,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data")
    p.add_argument("--out",required=True)
    p.add_argument("--mode",choices=["PREFLIGHT","SMOKE","CLASSICAL","NEURAL","TRANSFORMERS_BASELINE","TRANSFORMERS_ADVANCED","BASELINES","ADVANCED","RESUME","EXPORT","FULL","FINAL_EVALUATION"],default="PREFLIGHT")
    p.add_argument("--download-embeddings",action="store_true",help="Allow downloading original pretrained vector files")
    p.add_argument("--private-resume-export",action="store_true",help="Private bundle includes generated training text; never publish")
    p.add_argument("--resume-bundle",help="Trusted private bundle from an earlier session")
    p.add_argument("--resume-sha256",help="Trusted SHA-256 from the earlier session export")
    p.add_argument("--selection-only",action="store_true",help="Bounded acceptance of selection, both seed ensembles, distillation and augmented Top-3")
    p.add_argument("--ci-ephemeral",action="store_true",help="Retain metrics, discard verified checkpoints only within RUNNER_TEMP")
    p.add_argument("--smoke",action="store_true",help="Compatibility alias for SMOKE")
    p.add_argument("--authorize-full",action="store_true",help="Owner explicitly permits full computation; separate gate approval required")
    p.add_argument("--gate-approval")
    p.add_argument("--gate-approval-sha256")
    p.add_argument("--decision-sha256")
    p.add_argument("--through-task",help="Stop after this named transformer task; prior completed blocks are reused")
    p.add_argument("--reuse-block-results",action="store_true",help="Reuse verified transformer block outputs on the same revision and protocol")
    a = p.parse_args()
    mode = "SMOKE" if a.smoke else a.mode
    root = Path(a.out).resolve()
    if a.selection_only and (mode!="TRANSFORMERS_ADVANCED" or a.authorize_full): raise ValueError("--selection-only is limited to bounded TRANSFORMERS_ADVANCED")
    if a.ci_ephemeral:
        temp=os.environ.get("RUNNER_TEMP")
        if os.environ.get("GITHUB_ACTIONS")!="true" or not temp or root==Path(temp).resolve() or not root.is_relative_to(Path(temp).resolve()):
            raise PermissionError("Ephemeral cleanup is restricted to a dedicated GitHub Actions temp directory")
        if root.exists() and any(root.iterdir()): raise ValueError("Ephemeral acceptance requires a fresh directory")
    transformer_only=mode in ("TRANSFORMERS_BASELINE","TRANSFORMERS_ADVANCED")
    if (a.through_task or a.reuse_block_results) and (not transformer_only or a.ci_ephemeral or a.selection_only):
        raise ValueError("Block execution is restricted to regular transformer-only runs")
    if bool(a.resume_bundle)!=bool(a.resume_sha256) or (a.resume_bundle and mode!="RESUME" and not transformer_only):
        raise ValueError("Bundle and trusted digest are required together, only in RESUME")
    if a.private_resume_export and mode!="EXPORT": raise ValueError("Private export flag requires EXPORT")
    if a.resume_bundle: import_bundle(a.resume_bundle,a.resume_sha256,root,code_revision())
    root.mkdir(parents=True,exist_ok=True)
    previous_manifest=root/"manifest.json"
    full=(transformer_only and a.authorize_full) or mode in ("BASELINES","ADVANCED","FULL") or (mode=="RESUME" and previous_manifest.exists() and json.loads(previous_manifest.read_text()).get("experiment_kind")=="Full")
    if full and (root/"frozen_decision.json").exists(): raise PermissionError("Decision already frozen; do not retrain or overwrite")
    if full or mode=="FINAL_EVALUATION":
        from research_gate import require_gate
        if not a.authorize_full or data_protocol()!="V2" or a.ci_ephemeral:
            raise PermissionError("Explicit owner authorization and V2 required; no ephemeral full runs")
        require_gate(a.gate_approval,a.gate_approval_sha256,"B" if mode=="FINAL_EVALUATION" else "A",code_revision(),a.decision_sha256 if mode=="FINAL_EVALUATION" else None)
    if mode=="FINAL_EVALUATION":
        if not a.data: raise ValueError("--data required")
        from final_evaluation import final_test
        parts=splits(a.data)
        final_test(root,parts[2],code_revision(),a.gate_approval,a.gate_approval_sha256,a.decision_sha256)
        return
    if mode=="EXPORT":
        export_bundle(root,a.private_resume_export)
        return
    if not a.data: raise ValueError("--data is required")
    if mode!="PREFLIGHT": (root/"suite_complete.json").unlink(missing_ok=True)
    src = Path(__file__).resolve().parent
    data = str(Path(a.data).resolve())
    parts = splits(data)
    manifest = {"source_sha256":EXPECTED_SHA,"splits":verify_splits(parts),"mode":mode,**protocol_fields(),"experiment_kind":"Full" if full else "Smoke","selection_only":a.selection_only,"ci_ephemeral":a.ci_ephemeral,"code_revision":code_revision()}
    env={"python":platform.python_version(),"platform":platform.platform(),"disk_free":shutil.disk_usage(root).free}
    import psutil, torch
    env.update(ram_bytes=psutil.virtual_memory().total,available_ram_bytes=psutil.virtual_memory().available,cuda=torch.version.cuda,gpus=[{"name":torch.cuda.get_device_name(i),"vram_bytes":torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())])
    for package in ("torch","transformers","datasets","accelerate","numpy","pandas","scikit-learn","optuna","pyarrow","tokenizers","sentencepiece","nlpaug","navec","fasttext-wheel"):
        try: env[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: env[package]=None
    (root/"environment.json").write_text(json.dumps(env,indent=2))
    train,val = (parts[0],parts[1]) if full else (sample(parts[0],300),sample(parts[1],90))
    expected = val[["row_id","sentiment"]].rename(columns={"sentiment":"label"})
    if not full:
        manifest["smoke_train_ids"] = train.row_id.tolist()
        manifest["smoke_validation_ids"] = val.row_id.tolist()
    manifest_path=root/"manifest.json"
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        for k in ("source_sha256","splits","smoke_train_ids","smoke_validation_ids","data_protocol","split_manifest_sha256","experiment_kind","code_revision"):
            if old.get(k)!=manifest.get(k): raise ValueError("Incompatible suite manifest: "+k)
    tmp=manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest,indent=2))
    tmp.replace(manifest_path)
    if mode=="PREFLIGHT":
        print(json.dumps(manifest["splits"],indent=2))
        return
    statuses = {}
    block_mode=bool(a.through_task or a.reuse_block_results)
    cache_path=root/"suite_task_results.json"
    cache=json.loads(cache_path.read_text()) if block_mode and cache_path.exists() else {}
    reached=False
    class EndBlock(Exception): pass
    def atomic_cache():
        tmp=cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache,indent=2)); tmp.replace(cache_path)
    def task(name,fn):
        nonlocal reached
        if reached: raise EndBlock()
        entry=cache.get(name) if block_mode else None
        if entry:
            try:
                d=root/entry["directory"]
                if not d.resolve().is_relative_to(root): raise ValueError("Invalid cached directory")
                for filename,digest in entry["hashes"].items():
                    artifact=root/filename
                    if not artifact.resolve().is_relative_to(root) or file_sha(artifact)!=digest: raise ValueError("Cached artifact checksum mismatch")
                if entry["kind"]=="run":
                    if not (d/"best").is_dir() or not (d/"complete.json").is_file(): raise ValueError("Cached checkpoint missing")
                    value=(d,entry["args"])
                else:
                    value=json.loads((d/"validation_metrics.json").read_text())
                load_predictions([d/"validation_predictions.csv"],expected)
                statuses[name]={"status":"PASS","reused":True}
                reached=name==a.through_task
                (root/"suite_status.json").write_text(json.dumps(statuses,indent=2))
                return value
            except (OSError,ValueError,KeyError,AssertionError,TypeError) as exc:
                raise RuntimeError("Cached experiment damaged; restore the trusted private bundle: "+name) from exc

        try:
            value = fn()
            statuses[name] = {"status":"PASS"}
            if block_mode:
                is_run=isinstance(value,tuple)
                d=value[0] if is_run else root/name
                files=[d/"validation_metrics.json",d/"validation_predictions.csv"]
                if is_run: files += [d/"config.json",d/"complete.json",d/"reload_verified.json"]
                else: files += [d/"decision_policy.json"]
                if name=="distillation": files.append(root/"distillation_comparison.json")
                cache[name]={"kind":"run" if is_run else "policy","directory":d.relative_to(root).as_posix(),"args":value[1] if is_run else [],"hashes":{f.relative_to(root).as_posix():file_sha(f) for f in files}}
                atomic_cache()
            reached=name==a.through_task
            return value
        except Exception as exc:
            statuses[name] = {"status":"FAILED","error":str(exc)}
            traceback.print_exc()
            if block_mode: raise RuntimeError("Experiment block failed: "+name) from exc
            return None
        finally:
            (root/"suite_status.json").write_text(json.dumps(statuses,indent=2))
    def call(script, args):
        subprocess.run([sys.executable,str(src/script),*args],check=True)
    if (full and not transformer_only) or mode in ("SMOKE","CLASSICAL","RESUME"):
        task("classical",lambda:call("classical_runner.py",["--data",data,"--out",str(root/"classical")]+([] if full else ["--smoke"])+(["--resume"] if full or mode=="RESUME" else [])))
    if (full and not transformer_only) or mode in ("SMOKE","NEURAL","RESUME"):
        from neural_runner import EXPERIMENTS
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
            args=["--data",data,"--out",str(dest),"--experiment",name]+([] if full else ["--smoke"])
            kind=EXPERIMENTS[name][1]
            if kind in ("navec","fasttext"): args.extend(["--embedding",str(embedding(kind))])
            if not (dest/"best.pt").exists():
                if full:
                    call("neural_runner.py",args+(["--resume"] if (dest/"checkpoint.pt").exists() else []))
                else:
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
            info=api.model_info(MODELS[model])
            revisions[model]=info.sha
            if not revisions[model]: raise ValueError("Missing model commit SHA")
            revfile.write_text(json.dumps(revisions,indent=2))
        return revisions[model]
    def run(model,tech="baseline",seed=42,extra=(),variant=""):
        if a.ci_ephemeral and shutil.disk_usage(root).free<3*1024**3: raise RuntimeError("Insufficient CI disk for bounded run")
        dest=root/f"{model}_{tech}_{seed}{variant}"
        _,lr,epochs=BASELINE[model] if tech=="baseline" else (16,2e-5,2)
        batch=2 if model=="large" else (4 if model in ("rubert","sentiment","xlmr") else 8)
        args=["--data",data,"--out",str(dest),"--model",model,"--technique",tech,"--seed",str(seed),"--revision",revision(model),"--batch",str(batch),"--learning-rate",str(lr),"--epochs",str(epochs),*extra]+([] if full else ["--smoke"])
        if not (dest/"complete.json").exists():
            if not full and tech not in ("active","curriculum_historical") and not (dest/"paused.json").exists():
                call("transformer_runner.py",args+["--pause-after","2"])
            call("transformer_runner.py",args)
        call("transformer_runner.py",args+["--verify-only"])
        load_predictions([dest/"validation_predictions.csv"],expected)
        if a.ci_ephemeral:
            for ckpt in dest.rglob("checkpoint-*"):
                if ckpt.is_dir(): shutil.rmtree(ckpt)
            if tech!="baseline" or seed!=42 or variant:
                shutil.rmtree(dest/"best")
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
        policy_path=root/name/"decision_policy.json"
        policy_path.write_text(json.dumps({"label_mapping":{"0":"neutral","1":"positive","2":"negative"},"thresholds":list(t),"weights":weights,"selection_split":"validation","members":[str(Path(p).parent.relative_to(root)) for p in paths]},indent=2))
        from transformer_ensemble import predict
        restored=json.loads(policy_path.read_text())
        np.testing.assert_array_equal(predict(probs,restored["thresholds"]),np.asarray(__import__("pandas").read_csv(root/name/"validation_predictions.csv").prediction))
        if name.startswith("seed_ensemble"):
            values=[score(d) for d in members]
            report.update(individual_macro_f1=values,mean_macro_f1=float(np.mean(values)),std_macro_f1=float(np.std(values,ddof=1)))
            (root/name/"validation_metrics.json").write_text(json.dumps(report,indent=2))
        return report
    try:
        baselines={}
        for m in MODELS:
            value=task("baseline_"+m,lambda m=m:run(m))
            if value is not None: baselines[m]=value
        if mode not in ("TRANSFORMERS_BASELINE","BASELINES") and len(baselines)==len(MODELS):
            ranked=sorted(baselines,key=lambda m:score(baselines[m]),reverse=True)
            best=ranked[0]
            (root/"selection.json").write_text(json.dumps({"ranked":[{"model":m,"macro_f1":score(baselines[m])} for m in ranked],"teacher":best,"top3":ranked[:3],"selection_split":"validation"},indent=2))
            if a.ci_ephemeral:
                for m,(dest,_) in baselines.items():
                    if m!=best: shutil.rmtree(dest/"best")
            if len(ranked)>=3:
                members=[baselines[m] for m in ranked[:3]]
                task("top3",lambda:ensemble("top3",members))
                task("top3_weighted",lambda:ensemble("top3_weighted",members,weighted=True))
            else:
                statuses["top3"]={"status":"BLOCKED","error":"Fewer than three successful baselines"}
            task("thresholds",lambda:ensemble("thresholds",[baselines[best]],thresholds=True))
            def distill():
                teacher,args=baselines[best]
                call("transformer_runner.py",args+["--teacher-only"])
                result=run("tiny","distillation",extra=["--teacher-logits",str(teacher/"teacher_logits.csv"),"--learning-rate","3e-5","--epochs","3"])
                comparison={"teacher":best,"student":"tiny","student_baseline_macro_f1":score(baselines["tiny"]),"distilled_macro_f1":score(result),"baseline_resources":json.loads((baselines["tiny"][0]/"resources.json").read_text()),"student_resources":json.loads((result[0]/"resources.json").read_text()),"same_architecture_as_teacher":best=="tiny"}
                (root/"distillation_comparison.json").write_text(json.dumps(comparison,indent=2))
                return result
            task("distillation",distill)
            if a.ci_ephemeral: shutil.rmtree(baselines[best][0]/"best")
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
            if not a.selection_only:
                task("historical_rubert_exp17",lambda:run("rubert",extra=["--batch","8","--epochs","3","--accumulation","4","--scheduler","linear","--periodic-checkpoint-steps","500"],variant="_exp17"))
            advanced={}
            for tech in (["back_translation","contextual"] if a.selection_only else TECHNIQUES):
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
        if mode not in ("TRANSFORMERS_BASELINE","BASELINES") and len(baselines)!=len(MODELS):
            statuses["advanced"]={"status":"BLOCKED","error":"All five baselines must pass before selection"}
    except EndBlock:
        pass
    if a.through_task and not reached: raise ValueError('Unknown or unreachable transformer task: '+a.through_task)
    (root/"suite_status.json").write_text(json.dumps(statuses,indent=2))
    matrix=[]
    for f in sorted(root.rglob("validation_metrics.json")):
        cfg=f.with_name("config.json")
        info=json.loads(cfg.read_text()) if cfg.exists() else {}
        m=json.loads(f.read_text())
        reload=f.with_name("reload_verified.json")
        matrix.append({"experiment_id":f.parent.relative_to(root).as_posix(),"model":info.get("model",f.parent.name),"revision":info.get("revision"),"technique":info.get("technique"),"seed":info.get("seed"),"macro_f1":m.get("macro_f1"),"accuracy":m.get("accuracy"),"macro_precision":m.get("macro_precision"),"macro_recall":m.get("macro_recall"),"weighted_f1":m.get("weighted_f1"),"per_class":m.get("per_class"),"trainable_parameters":m.get("trainable_parameters"),"model_bytes":m.get("model_bytes"),"inference_seconds":m.get("inference_seconds"),"validation_rows":len(val),"restore":json.loads(reload.read_text()) if reload.exists() else None,"experiment_kind":"Full" if full else "Smoke","data_protocol":data_protocol()})
    (root/"experiment_matrix.json").write_text(json.dumps(matrix,indent=2))
    print(json.dumps({"status":statuses,"experiment_matrix":matrix},indent=2))
    if not statuses or any(s["status"]!="PASS" for s in statuses.values()):
        raise SystemExit(1)
    if full and mode!="BASELINES" and not transformer_only:
        from final_evaluation import freeze
        freeze(root,val,code_revision())
    if a.through_task: return
    (root/"suite_complete.json").write_text(json.dumps({"mode":mode,"status":"PASS","experiment_kind":"Full" if full else "Smoke","note":"Final test requires separate GATE B approval; no Test metrics generated here"},indent=2))


if __name__=="__main__":
    main()
