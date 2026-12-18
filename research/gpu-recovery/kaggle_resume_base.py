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

# Digests derived from the verified original archives, not from mounted metadata.
EXTRACTED = {'SpeechSense-V2-Tiny-step15750-116ce56c5f13': {'environment.json': 'aff76edc4a4f7845f771a1b8e0706d8dafe282fb1506654db3c2e993d3cae30a', 'manifest.json': '93752c35775005cae4b0ea7028ae0841173980cc7302ca6865a9484582e55cfc', 'model_revisions.json': 'e65e866cf49655f7aefc94e255316e8bbc2bf5f61f352a926891052b696f7a7d', 'tiny_baseline_42/best/config.json': '01f174cee1d2ba0a761fb127d846099470644decb82a50f3a6e7f9eea9d4373b', 'tiny_baseline_42/best/model.safetensors': 'ead8bdbe24e740534e815f1993cdb967931978e38ef02f9faf4b20bb9e8ba35b', 'tiny_baseline_42/best/special_tokens_map.json': '5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a', 'tiny_baseline_42/best/tokenizer.json': 'ff7b8a463c3ea33770c94b6e29420b1bb7ef3b7c5c946ee77c881b4bd7eb6d2f', 'tiny_baseline_42/best/tokenizer_config.json': '71b22b163773e6d2a3bc53236a6dca9245f2e0422b09e2d9597dbf02825c7135', 'tiny_baseline_42/best/training_args.bin': '848d9d389e09f54d1e97a788e26f654bdca7f9d0d469377d143d798cf171f21c', 'tiny_baseline_42/best/vocab.txt': 'f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0', 'tiny_baseline_42/checkpoint-15750/config.json': '01f174cee1d2ba0a761fb127d846099470644decb82a50f3a6e7f9eea9d4373b', 'tiny_baseline_42/checkpoint-15750/model.safetensors': 'ead8bdbe24e740534e815f1993cdb967931978e38ef02f9faf4b20bb9e8ba35b', 'tiny_baseline_42/checkpoint-15750/optimizer.pt': 'a915d13ec4304c2cc1ce657f87d435d6da3ed8720c95e06d1f59eaab05473517', 'tiny_baseline_42/checkpoint-15750/rng_state.pth': '912615c1dad3b8d59932fcdd271e8c91b52e4767d47398f245f6e6677696ef8b', 'tiny_baseline_42/checkpoint-15750/scaler.pt': 'b21c5349d5e7d02de630ebc1cb53ade1d9c6079eeb8594d223bb786011a0428b', 'tiny_baseline_42/checkpoint-15750/scheduler.pt': '8ad7a0439533df470c42539eef7e8beb4baf710d5b76a45a95af6ad45babd908', 'tiny_baseline_42/checkpoint-15750/trainer_state.json': 'a6388cc7b847e0d9b2cf785c34f9a2e788cd5024cb272c526f2d0f3bb7dced8a', 'tiny_baseline_42/checkpoint-15750/training_args.bin': '848d9d389e09f54d1e97a788e26f654bdca7f9d0d469377d143d798cf171f21c', 'tiny_baseline_42/complete.json': 'f3f05bb542ec6f9b78ca5fda81fa289e9788ff5ddca871ab29c99890cf64e016', 'tiny_baseline_42/config.json': '8194b5b3ee3f4492895336ac1f5edcca9867e56a39b8dad021039de4e7da071e', 'tiny_baseline_42/effective_train_ids.csv': '4ea881bc4955c50efedbd68b591552a290f346b9751e19faf1034e961251ff47', 'tiny_baseline_42/history.json': 'fa900f1ccbbfc2ae26ce26150e47bb70b4f17a52518e0f838e2df91d5c27a500', 'tiny_baseline_42/parameter_report.json': 'd6d88bcf4a62ccdcf869dae7ca62448a0f5f1ce986298733e8ede8a19d91efc8', 'tiny_baseline_42/resources.json': '98d5f6ad70b4c14fa3717859104b1c3995a3ab40d3d69f7ef5fbb5e753ce2d00', 'tiny_baseline_42/validation_metrics.json': '1cb7abc5122d99f557d9e85ab80d561536f3f957d901f69625e94f1468d65194', 'tiny_baseline_42/validation_predictions.csv': '2966fa57ddc6dfc6b853debc6c36c91a0ce91ed35a0aaebe154917388f7b8cbc', 'export_checksums.json': '58658a85f5764a748cbbbece6a2fc03aaa908ac57e2a031d7f9b1c28b9a6223f', 'resume_bundle.json': '5ae65cb376d1ccc74ae08f39042c5af93e9e17d8e49968029a16a08e98b5c27c'}, 'SpeechSense-V2-RuBERT-base-step10500-3c658d9bb1c7': {'rubert_baseline_42/checkpoint-10500/optimizer.pt': '15b211d6ffd482fde331c0c8da991365a8792343d6aca3aff4738b8fd9100c3b', 'rubert_baseline_42/checkpoint-10500/scheduler.pt': '4121fcc118108cb6e88dbe605c2d15147f3803ea2c262278b374efbc176015ca', 'rubert_baseline_42/checkpoint-10500/model.safetensors': '7daff6aff64e5c277e59730f84681cf560d4eb7a8a48b29361d7a011dc84ff0b', 'rubert_baseline_42/checkpoint-10500/training_args.bin': '7842aa4847e1f16a6bd12c3cd90dae5d4520b22014fb00dadce0bce5e4cc523f', 'rubert_baseline_42/checkpoint-10500/config.json': '298c0f71ded614212d9d18f7ae1d5d4a400285eb81eccfbd5bc51ea399df1d15', 'rubert_baseline_42/checkpoint-10500/rng_state.pth': 'c1e9ef3062d58c4c00a1350490397e3f904c2c956dd2f84a7bc63ab193252015', 'rubert_baseline_42/checkpoint-10500/scaler.pt': 'b21c5349d5e7d02de630ebc1cb53ade1d9c6079eeb8594d223bb786011a0428b', 'rubert_baseline_42/checkpoint-10500/trainer_state.json': '2ddfd119d5cfcca3d1b36c947c6f9bac84dd9af9e3d417634b448a82a5eed076', 'resume_manifest.json': 'ad6032308a41d48e64f41d20b2060cffbdeeec1e1d13884358d8eac9e65d1efe'}}

def verified_mounted_tree(root, expected):
    visible={p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file()}
    if set(visible) != set(expected):
        raise RuntimeError(f"Unpacked checkpoint layout mismatch for {root.name}")
    for key, path in visible.items():
        if path.is_symlink() or sha(path) != expected[key]:
            raise RuntimeError(f"Unpacked checkpoint checksum mismatch: {key}")
    return visible

def restore_extracted(tiny, base, results):
    results.mkdir(parents=True)
    for root in (tiny, base):
        for key, path in verified_mounted_tree(root,EXTRACTED[root.name]).items():
            if key in {"export_checksums.json","resume_bundle.json","resume_manifest.json"}: continue
            dst=results/key
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dst)
    state=results/"rubert_baseline_42/checkpoint-10500/trainer_state.json"
    data=json.loads(state.read_text())
    if (data["global_step"], data["max_steps"], Path(data["best_model_checkpoint"]).name) != (10500,31500,"checkpoint-10500"):
        raise RuntimeError("Unexpected checkpoint progress / best pointer")
    shutil.copyfile(state,results.parent/"original_trainer_state.json")
    print("Individually verified all files in both Kaggle-extracted checkpoints.",flush=True)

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
            g=one(I,GATE)
            if (g.parent/TINY).is_file() and (g.parent/BASE).is_file():
                paths=[g,g.parent/TINY,g.parent/BASE]
            else:
                paths=[g,g.parent/Path(TINY).stem,g.parent/Path(BASE).stem]
                if not all(p.is_dir() for p in paths[1:]):
                    raise RuntimeError("Both original ZIPs or both Kaggle-extracted directories are required")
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
        stage=t/"verified"
        if tiny.is_dir() and base.is_dir():
            restore_extracted(tiny,base,stage/"results")
        else:
            stager=t/"stage_resume.py"
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/SamDerden/SpeechSense/{RECOVERY}/research/gpu-recovery/stage_resume.py",stager)
            archive=t/"stage_input.zip"
            with ZipFile(archive,"w",compression=ZIP_STORED) as z: z.write(data,data.name)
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
