"""Private rehearsal: fetch exactly the already evaluated model artifact from S3."""
import hashlib
import json
from pathlib import Path
import tarfile

from server.weighted import VERSION, MEMBERS, WEIGHTS, LABELS

KEY = "speechsense-weighted-top3-v2-08187.tar"
SIZE = 1552855040
ARCHIVE_SHA = "b3bbaa07917684d160f5ff3416c7d0db66be07d38f0e4801fc5e044d55e1432c"
CONFIG_SHA = "f789cd9d61df8738b17d41f50b9bab7597d02f4374699c5a2c62e62b3e139ca3"
FILENAMES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
MODEL_SHA = (
    "ead8bdbe24e740534e815f1993cdb967931978e38ef02f9faf4b20bb9e8ba35b",
    "7a4e8e67b38fbcb5f4b999263ad14d2c6fa38bbdedfebf6a377cb8b8e17e84d9",
    "931a95bf0825a5b05f40295c7ee8303b4552a48b77b902656e34a1a3979a4553",
)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def unpack(archive, root):
    if archive.stat().st_size != SIZE or digest(archive) != ARCHIVE_SHA:
        raise ValueError("Invalid weighted-ensemble archive")
    ordered = [f"{name}/{filename}" for name in MEMBERS for filename in FILENAMES]
    with tarfile.open(archive, "r:") as t:
        entries = t.getmembers()
        if len(entries) != len(ordered) or {e.name for e in entries} != set(ordered) or not all(e.isfile() for e in entries):
            raise ValueError("Unexpected archive members")
        t.extractall(root, filter="data")
    models = []
    for name, weight, expected in zip(MEMBERS, WEIGHTS, MODEL_SHA):
        files = {f: digest(root / name / f) for f in FILENAMES}
        if files["model.safetensors"] != expected:
            raise ValueError("Unexpected checkpoint")
        m = {"model_version":"speechsense-v2-"+name, "format":"hf", "label_mapping":dict(zip(map(str, range(3)), LABELS)), "files":files, "decision_policy":{"thresholds":[0,0,0]}}
        raw = json.dumps(m, sort_keys=True).encode()
        (root/name/"manifest.json").write_bytes(raw)
        models.append({"name":name, "weight":weight, "manifest_sha256":hashlib.sha256(raw).hexdigest(), "weights_sha256":expected})
    config = root/"ensemble.json"
    config.write_text(json.dumps({"version":VERSION, "labels":list(LABELS), "max_length":128, "data_protocol":"V2", "selection_split":"validation", "test_used_for_selection":False, "members":models},sort_keys=True))
    if digest(config) != CONFIG_SHA:
        raise ValueError("Unexpected ensemble config")
    return config
