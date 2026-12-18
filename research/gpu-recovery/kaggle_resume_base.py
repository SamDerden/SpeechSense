"""Recover the exact approved SpeechSense V2 RuBERT-base checkpoint on Kaggle 2xT4."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import hashlib, json, os, shutil, subprocess as sp, sys, tempfile, urllib.request

REV = "03d2db729314f5a54aa51b39a17a1b6fc828a64a"
RECOVERY = "3a5f733cdb9c20b4773f45c4a4a626e8680fcabe"
BASE_REV = "4036cab694767a299f2b9e6492909664d9414229"
DATA_SHA = "a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae"
CSV_SHA = "278331311337853fc1291bbb97e95e3417ef080915d282c9529f7824a4e8a9c3"
SPLIT_SHA = "6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61"
GATE_SHA = "1972793ac9370518ef83a9cd1346fa42a5f580174a9eb828be67e00a8a7e6450"
OUTER_SHA = "19b381df67ad52f76479c28fb527059e7146e182ce7f8f0de03604c0c2740c30"
GATE = "gate_a_transformers_v2_03d2db7.json"
TINY = "SpeechSense-V2-Tiny-step15750-116ce56c5f13.zip"
BASE = "SpeechSense-V2-RuBERT-base-step10500-3c658d9bb1c7.zip"
OUTER = "SpeechSense-V2-Private-Resume-Step10500.zip"
I = Path("/kaggle/input")
W = Path("/kaggle/working")
O = W / "speechsense_v2_transformers_03d2db72"
C = W / "SpeechSense_03d2db72"
P = Path("/tmp/speechsense-v2-py311/bin/python")
LOG = W / "speechsense_rubert_resume.log"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def one(root, name):
    hits = list(root.rglob(name))
    if len(hits) != 1: raise RuntimeError(f"Expected one {name}; found {len(hits)}")
    return hits[0]

def run(*a, **k):
    sp.run([str(x) for x in a], check=True, **k)

def main():
    if not I.is_dir() or not W.is_dir(): raise RuntimeError("Run on Kaggle only")
    if O.exists(): raise RuntimeError("Existing output: inspect prior run, do not overwrite")
    if shutil.disk_usage(W).free < 9 * 1024**3: raise RuntimeError("Recovery requires 9 GiB free")
    outer = list(I.rglob(OUTER))
    if len(outer) > 1: raise RuntimeError("Duplicate recovery archives")
    with tempfile.TemporaryDirectory(dir=W, prefix=".ss-resume-") as scratch:
        t = Path(scratch)
        if outer:
            if sha(outer[0]) != OUTER_SHA: raise RuntimeError("Recovery archive SHA mismatch")
            with ZipFile(outer[0]) as z:
                if set(z.namelist()) != {TINY, BASE, GATE} or len(z.namelist()) != 3:
                    raise RuntimeError("Unexpected recovery archive members")
                z.extractall(t)
            paths = [t/n for n in (GATE,TINY,BASE)]
        else:
            paths = [one(I,n) for n in (GATE,TINY,BASE)]
        gate,tiny,base = paths
        if sha(gate) != GATE_SHA: raise RuntimeError("Gate A SHA mismatch")
        if not C.exists(): run("git","clone","https://github.com/SamDerden/SpeechSense.git",C)
        run("git","fetch","origin",REV,cwd=C)
        run("git","checkout","--detach",REV,cwd=C)
        if sp.check_output(["git","rev-parse","HEAD"],cwd=C,text=True).strip() != REV:
            raise RuntimeError("Pinned code revision mismatch")
        uv = shutil.which("uv")
        if uv is None:
            run(sys.executable,"-m","pip","install","uv")
            uv = shutil.which("uv")
        if not P.is_file(): run(uv,"venv","--python","3.11",P.parent.parent)
        (t/"constraints.txt").write_text("torch==2.16.0\ntransformers==4.49.0\n")
        run(uv,"pip","install","--python",P,"-r",C/"requirements-kaggle.txt","-c",t/"constraints.txt")
        run(uv,"pip","check","--python",P)
        run(P,"-c","import sys, torch; from transformers import TrainingArguments; assert sys.version_info[:2]==(3,11); assert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2)); assert TrainingArguments('/tmp/ss-args').n_gpu==2; print('Exact topology: 2 T4, AMP enabled for runner')")
        source = one(I,"merged_sentiment_dataset.csv")
        if sha(source) != CSV_SHA: raise RuntimeError("Private dataset CSV SHA mismatch")
        data = W/"merged_sentiment_dataset.csv.gz"
        if not data.exists():
            g=t/"data.gz"
            with source.open("rb") as fi,g.open("wb") as fo,sp.Popen(["gzip","-1","-n","-c"],stdin=fi,stdout=sp.PIPE) as p:
                if len(p.stdout.read(10))!=10: raise RuntimeError("Failed to compress the dataset")
                fo.write(bytes.fromhex("1f8b080821afcc6a0403"))
                fo.write(b"merged_sentiment_dataset.csv\x00")
                shutil.copyfileobj(p.stdout,fo)
                if p.wait() != 0: raise RuntimeError("gzip failed")
            if sha(g) != DATA_SHA: raise RuntimeError("Reconstructed archive differs")
            g.replace(data)
        if sha(data) != DATA_SHA: raise RuntimeError("Dataset archive SHA mismatch")
        split = W/"speechsense_v2_data"/"split_manifest.csv"
        if not split.exists(): run(P,"src/dataset_v2.py","--data",data,"--out",split.parent,cwd=C)
        if sha(split) != SPLIT_SHA: raise RuntimeError("Frozen split SHA mismatch")
        stager=t/"stage_resume.py"
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/SamDerden/SpeechSense/{RECOVERY}/research/gpu-recovery/stage_resume.py",stager)
        archive=t/"stage_input.zip"
        with ZipFile(archive,"w",compression=ZIP_STORED) as z: z.write(data,data.name)
        stage=t/"verified"
        run(P,stager,"--data",archive,"--split",split,"--gate",gate,"--tiny",tiny,"--rubert",base,"--destination",stage)
        results=stage/"results"
        state=results/"rubert_baseline_42/checkpoint-10500/trainer_state.json"
        s=json.loads(state.read_text())
        s["best_model_checkpoint"]=str(O/f"rubert_baseline_42/checkpoint-{s['global_step']}")
        state.write_text(json.dumps(s,indent=2))
        revs=results/"model_revisions.json"
        revdata=json.loads(revs.read_text())
        if revdata.get("rubert") not in (None,BASE_REV):
            raise RuntimeError("RuBERT revision differs from recovery pin")
        revdata["rubert"]=BASE_REV
        revs.write_text(json.dumps(revdata,indent=2))
        shutil.copyfile(gate,results/"gate_a.json")
        shutil.copyfile(stage/"original_trainer_state.json",results/"original_rubert_trainer_state_10500.json")
        if O.exists(): raise RuntimeError("Closing to protect a concurrently created output")
        results.rename(O)
    env={**os.environ,"SPEECHSENSE_DATA_PROTOCOL":"V2","SPEECHSENSE_V2_MANIFEST":str(split),"PYTHONUNBUFFERED":"1"}
    print("Verified checkpoint 10500/31500 staged. Launching Gate A suite through RuBERT-base; Tiny is reused.",flush=True)
    run(P,"src/run_suite.py","--mode","TRANSFORMERS_ADVANCED","--authorize-full",
        "--gate-approval",O/"gate_a.json","--gate-approval-sha256",GATE_SHA,
        "--data",data,"--out",O,"--reuse-block-results","--through-task","baseline_rubert",cwd=C,env=env)

if __name__=="__main__":
    main()
