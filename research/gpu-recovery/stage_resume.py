"""Stage trusted SpeechSense V2 inputs, checking all pinned artifacts."""
import argparse, hashlib, json, shutil, tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REV="03d2db729314f5a54aa51b39a17a1b6fc828a64a"
SPLIT="6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61"
DATA="a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae"
GATE="1972793ac9370518ef83a9cd1346fa42a5f580174a9eb828be67e00a8a7e6450"
TINY="116ce56c5f13bc7b8b0e1a4736f81386ca6730b78063eb9649a54fb5dbce8ee7"
RUBERT="3c658d9bb1c7df98136aa3afc7be628ece9b435c2cb609ca31a82e49c528cada"
STATE={"model.safetensors","optimizer.pt","scheduler.pt","rng_state.pth","scaler.pt","config.json","training_args.bin","trainer_state.json"}


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def check(p,wanted):
    if sha(p)!=wanted: raise ValueError(f"{p.name}: SHA mismatch")


def extract(z,name,dest):
    p=PurePosixPath(name)
    if p.is_absolute() or "\\" in name or ".." in p.parts: raise ValueError("Unsafe member")
    f=dest.joinpath(*p.parts)
    f.parent.mkdir(parents=True,exist_ok=True)
    with z.open(name) as a,f.open("xb") as b: shutil.copyfileobj(a,b,1024**2)


def main(a):
    for p,d in [(a.split,SPLIT),(a.gate,GATE),(a.tiny,TINY),(a.rubert,RUBERT)]:
        if p: check(p,d)
    dest=a.destination.resolve()
    if dest.exists(): raise FileExistsError(dest)
    tmp=Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        with ZipFile(a.data) as z:
            if z.namelist()!=["merged_sentiment_dataset.csv.gz"]: raise ValueError("Unexpected data members")
            extract(z,z.namelist()[0],tmp)
        check(tmp/"merged_sentiment_dataset.csv.gz",DATA)
        shutil.copyfile(a.gate,tmp/"gate_a.json")
        shutil.copyfile(a.split,tmp/"split_manifest.csv")
        results=tmp/"results"
        results.mkdir()
        if a.tiny:
            with ZipFile(a.tiny) as z:
                for n in z.namelist(): extract(z,n,results)
        if a.rubert:
            with ZipFile(a.rubert) as z:
                m=json.loads(z.read("resume_manifest.json"))
                if (m["revision"],m["split_manifest_sha256"],m["experiment"],m["step"])!=(REV,SPLIT,"rubert_baseline_42",10500) or set(m["files"])!=STATE:
                    raise ValueError("Unexpected RuBERT provenance or files")
                d="rubert_baseline_42/checkpoint-10500"
                for n,v in m["files"].items():
                    extract(z,f"{d}/{n}",results)
                    f=results/d/n
                    if f.stat().st_size!=v["bytes"]: raise ValueError("Wrong size")
                    check(f,v["sha256"])
                f=results/d/"trainer_state.json"
                state=json.loads(f.read_text())
                if (state["global_step"],state["max_steps"],Path(state["best_model_checkpoint"]).name)!=(10500,31500,"checkpoint-10500"):
                    raise ValueError("Unexpected checkpoint progress / best pointer")
                shutil.copyfile(f,tmp/"original_trainer_state.json")
                state["best_model_checkpoint"]=str(dest/"results"/d)
                f.write_text(json.dumps(state,indent=2))
        tmp.replace(dest)
        print(dest)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","split","gate","destination"): p.add_argument("--"+k,required=True,type=Path)
    for k in ("tiny","rubert"): p.add_argument("--"+k,type=Path)
    main(p.parse_args())
