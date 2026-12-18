"""Versioned CPU INT8 Whisper derived from the verified original weights."""
import argparse
import hashlib
import json
import re
from pathlib import Path

FORMAT = "whisper-ct2-int8"
REQUIRED = {"model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"}
ALLOWED = REQUIRED | {"vocabulary.json", "vocabulary.txt"}
SOURCE_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_files(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid CT2 bundle directory")
    result = set()
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Unexpected CT2 bundle entry")
        if path.name != "manifest.json":
            result.add(path.name)
    if not REQUIRED.issubset(result) or not result <= ALLOWED or not result & {"vocabulary.json","vocabulary.txt"}:
        raise ValueError("Invalid CT2 bundle file set")
    return result


def verify_ct2(root, expected_sha, source_sha):
    root = Path(root)
    if not re.fullmatch(r"[a-f0-9]{64}",expected_sha or "") or not re.fullmatch(r"[a-f0-9]{64}",source_sha or ""):
        raise ValueError("Trusted CT2 and original manifest hashes required")
    files = bundle_files(root)
    manifest = root/"manifest.json"
    if manifest.is_symlink() or digest(manifest) != expected_sha:
        raise ValueError("CT2 manifest checksum mismatch")
    info = json.loads(manifest.read_text())
    if (info.get("format") != FORMAT or info.get("source_revision") != SOURCE_REVISION
        or info.get("source_manifest_sha256") != source_sha or info.get("quantization") != "int8"):
        raise ValueError("Incorrect CT2 provenance")
    if set(info.get("files",{})) != files:
        raise ValueError("CT2 manifest file mismatch")
    for name in files:
        if digest(root/name) != info["files"][name]:
            raise ValueError("CT2 artifact checksum mismatch")
    return info


def convert(source, stage, source_sha):
    from server.app import verify_model_manifest
    source,stage=Path(source),Path(stage)
    verify_model_manifest(source,source_sha,kind="asr")
    info=json.loads((source/"manifest.json").read_text())
    if info.get("source") != {"repo":"openai/whisper-small","revision":SOURCE_REVISION}:
        raise ValueError("Unexpected source revision")
    if stage.is_symlink() or not stage.is_dir() or any(stage.iterdir()):
        raise ValueError("Expected empty private conversion folder")
    import os
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    torch.set_num_threads(1)
    import ctranslate2
    from ctranslate2.converters import TransformersConverter
    TransformersConverter(str(source),copy_files=["tokenizer.json","preprocessor_config.json"],
        load_as_float16=True,low_cpu_mem_usage=True,trust_remote_code=False).convert(
            str(stage),quantization="int8",force=True)
    files=bundle_files(stage)
    manifest={"format":FORMAT,"model_version":"whisper-small-973afd2-ct2-int8",
              "source_revision":SOURCE_REVISION,"source_manifest_sha256":source_sha,
              "quantization":"int8","converter_version":ctranslate2.__version__,
              "files":{name:digest(stage/name) for name in sorted(files)}}
    (stage/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    sha=digest(stage/"manifest.json")
    verify_ct2(stage,sha,source_sha)
    print("CT2_BUNDLE_VERIFIED",sha,sum((stage/name).stat().st_size for name in files),flush=True)
    return sha


def load_cpu_asr(root, expected_sha, source_sha, threads=1, *, demo_repeat_guard=False):
    verify_ct2(root,expected_sha,source_sha)
    from faster_whisper import WhisperModel
    model=WhisperModel(str(root),device="cpu",compute_type="int8",cpu_threads=threads,
                       num_workers=1,local_files_only=True)
    def recognize(samples):
        # The rehearsal decoder suppresses repeated token phrases and prevents a
        # corrupted previous segment from priming later segments. No text is cut.
        repeat_options = {"no_repeat_ngram_size": 4} if demo_repeat_guard else {}
        segments,_=model.transcribe(samples,language="ru",task="transcribe",
            beam_size=5,best_of=5,temperature=0.0,without_timestamps=False,
            condition_on_previous_text=not demo_repeat_guard,vad_filter=False,**repeat_options)
        return " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
    return recognize


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--stage",type=Path,required=True)
    parser.add_argument("--source-sha",required=True)
    args=parser.parse_args()
    convert(args.source,args.stage,args.source_sha)
