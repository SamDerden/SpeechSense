"""Explicit, offline-verifiable installer for the temporary demo classifier.

Does not change service configuration, OOD admission, or tokens. This external
classifier is not a result of the SpeechSense V2 model-selection experiment.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen

from server.app import verify_model_manifest
from server.install_asr import copy_verified

REPOSITORY = "seara/rubert-tiny2-russian-sentiment"
REVISION = "ad9be38671d4444945734cce7cdaadacc5002cc4"
VERSION = "temporary-seara-rubert-tiny2-ad9be386"
MANIFEST_SHA = "e5243fb05f0695388b39bdce8abdef7877b24f89ee26d7adbc5e31db5cc03c08"
LABEL_MAPPING = {"0": "neutral", "1": "positive", "2": "negative"}
FILES = {
    "config.json": (911, "3b680574fc79d5c2a314600ba3d0c216cd9e65f86f2049dec5972ab2fcb6dbcc"),
    "model.safetensors": (116801868, "989424a83d6816d853571fd48926906f723c28d65b962d31ceca6029781c737e"),
    "special_tokens_map.json": (125, "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"),
    "tokenizer.json": (2413536, "ce51cde5df60ecb167abec4c90db11360482150628f7a91f3e316df6d6ff6f6f"),
    "tokenizer_config.json": (368, "4466c2e475c434d35bce0f4a46f918730155386b50582fa3742b7b7d67897e96"),
    "vocab.txt": (1080667, "f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0"),
}


def manifest_bytes():
    manifest = {
        "format": "hf", "model_version": VERSION, "label_mapping": LABEL_MAPPING,
        "decision_policy": {"thresholds": [0, 0, 0]},
        "files": {name: digest for name, (_, digest) in FILES.items()},
        "origin": {
            "repository": REPOSITORY, "revision": REVISION, "license": "MIT",
            "quality_claim": "external temporary classifier, not SpeechSense V2 winner",
        },
    }
    raw = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Trusted sentiment manifest changed")
    return raw


def verify(bundle):
    bundle = Path(bundle)
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError("Expected a genuine model directory")
    verify_model_manifest(bundle, MANIFEST_SHA, VERSION)
    mapping = json.loads((bundle / "config.json").read_text())["id2label"]
    if mapping != LABEL_MAPPING:
        raise ValueError("Unexpected upstream classifier label mapping")
    return MANIFEST_SHA


def install(target):
    target = Path(target)
    if target.is_symlink() or target.exists():
        raise ValueError("Choose a new private path; installer never replaces a model")
    parent = target.parent
    if not parent.is_dir() or shutil.disk_usage(parent).free < sum(n for n, _ in FILES.values()) + 32 * 1024**2:
        raise ValueError("Private destination is missing or has insufficient space")
    deadline = time.monotonic() + 180
    with tempfile.TemporaryDirectory(prefix=".sentiment-", dir=parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir(mode=0o700)
        for name, (size, digest) in FILES.items():
            url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=30) as src:
                copy_verified(src, stage / name, (size, "sha256", digest), deadline)
        (stage / "manifest.json").write_bytes(manifest_bytes())
        verified = verify(stage)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)
    return verified


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--install", type=Path)
    modes.add_argument("--verify", type=Path)
    args = parser.parse_args()
    digest = verify(args.verify) if args.verify else install(args.install)
    print("SENTIMENT_BUNDLE_VERIFIED", VERSION, digest)
