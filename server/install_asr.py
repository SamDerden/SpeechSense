"""Provision the exact public Whisper revision previously used in SpeechSense CI.

This module never selects or downloads a sentiment model. Run explicitly, not at
normal application startup. The caller supplies an empty private staging folder.
"""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from urllib.request import urlopen

REPO = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
VERSION = "whisper-small-" + REVISION[:7]
ROOT_URL = "https://huggingface.co"
FILES = frozenset({
    "config.json", "generation_config.json", "model.safetensors",
    "added_tokens.json", "merges.txt", "normalizer.json",
    "preprocessor_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
})
MAX_TOTAL = 1_100_000_000


def metadata(entries):
    """Use Git object IDs for ordinary files and LFS SHA-256 for weights."""
    selected = {}
    for entry in entries:
        name = entry.get("path")
        if name not in FILES:
            continue
        if entry.get("type") != "file" or name in selected:
            raise ValueError("Invalid source tree")
        size = entry.get("size")
        if not isinstance(size, int) or not 0 < size <= MAX_TOTAL:
            raise ValueError("Invalid source size")
        lfs = entry.get("lfs")
        if lfs:
            digest = lfs.get("oid", "")
            if lfs.get("size") != size or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid source LFS digest")
            algorithm = "sha256"
        else:
            digest = entry.get("oid", "")
            if not re.fullmatch(r"[a-f0-9]{40}", digest):
                raise ValueError("Invalid source Git digest")
            algorithm = "git-sha1"
        if name == "model.safetensors" and algorithm != "sha256":
            raise ValueError("Weight digest must be SHA-256")
        selected[name] = (size, algorithm, digest)
    if set(selected) != FILES or sum(v[0] for v in selected.values()) > MAX_TOTAL:
        raise ValueError("Incomplete or oversized source tree")
    return selected


def copy_verified(stream, destination, spec, deadline):
    size, algorithm, expected = spec
    sha = hashlib.sha256()
    git = hashlib.sha1(usedforsecurity=False)
    git.update(("blob %d\0" % size).encode("ascii"))
    count = 0
    with destination.open("xb") as target:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("Download deadline exceeded")
            block = stream.read(1024 * 1024)
            if not block:
                break
            count += len(block)
            if count > size:
                raise ValueError("Source exceeded expected length")
            sha.update(block)
            git.update(block)
            target.write(block)
    if count != size or (sha.hexdigest() if algorithm == "sha256" else git.hexdigest()) != expected:
        raise ValueError("Source checksum mismatch")
    return sha.hexdigest()


def install(stage):
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir() or any(stage.iterdir()):
        raise ValueError("Expected an empty private staging directory")
    deadline = time.monotonic() + 420
    with urlopen(f"{ROOT_URL}/api/models/{REPO}/tree/{REVISION}", timeout=30) as response:
        raw = response.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Unexpected source metadata size")
    selected = metadata(json.loads(raw))
    size = sum(v[0] for v in selected.values())
    if shutil.disk_usage(stage).free < size + 32 * 1024 * 1024:
        raise ValueError("Insufficient volume space")
    files = {}
    for name in sorted(FILES):
        with urlopen(f"{ROOT_URL}/{REPO}/resolve/{REVISION}/{name}", timeout=30) as response:
            files[name] = copy_verified(response, stage / name, selected[name], deadline)
        print("ASR_FILE_VERIFIED", name, selected[name][0], flush=True)
    manifest = {
        "format": "whisper", "model_version": VERSION,
        "source": {"repo": REPO, "revision": REVISION}, "files": files,
    }
    raw = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    (stage / "manifest.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    from server.app import verify_model_manifest
    verify_model_manifest(stage, digest, kind="asr")
    print("ASR_BUNDLE_VERIFIED", VERSION, digest, size, flush=True)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, type=Path)
    args = parser.parse_args()
    install(args.stage)
