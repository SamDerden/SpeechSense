"""Private rehearsal: fetch exactly the already evaluated model artifact from S3."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import tarfile
from contextlib import asynccontextmanager

from server.weighted import factory, VERSION, MEMBERS, WEIGHTS, LABELS

KEY = "speechsense-weighted-top3-v2-08187.tar"
SIZE = 1552855040
ARCHIVE_SHA = "b3bbaa07917684d160f5ff3416c7d0db66be07d38f0e4801fc5e044d55e1432c"
OOD_KEY = "speechsense-char-c8-verified.json"
OOD_SHA = "cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf"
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

def app():
    from server.demo_app import demo_config
    demo_config(os.environ)
    import boto3
    from botocore.config import Config
    with tempfile.NamedTemporaryFile(prefix="speechsense-weighted-", suffix=".tar") as archive:
        s3 = boto3.client("s3", endpoint_url=os.environ["SPEECHSENSE_MODEL_BUCKET_ENDPOINT"], region_name=os.environ["SPEECHSENSE_MODEL_BUCKET_REGION"], aws_access_key_id=os.environ["SPEECHSENSE_MODEL_BUCKET_KEY"], aws_secret_access_key=os.environ["SPEECHSENSE_MODEL_BUCKET_SECRET"], config=Config(s3={"addressing_style":"path"}, connect_timeout=10, read_timeout=60, retries={"max_attempts":2, "mode":"standard"}))
        bucket = os.environ["SPEECHSENSE_MODEL_BUCKET_NAME"]
        if s3.head_object(Bucket=bucket, Key=KEY)["ContentLength"] != SIZE:
            raise ValueError("Unexpected object size")
        s3.download_file(bucket, KEY, archive.name)
        root = Path(tempfile.mkdtemp(prefix="speechsense-weighted-models-"))
        config = unpack(Path(archive.name), root)
    ood = root / OOD_KEY
    if s3.head_object(Bucket=bucket, Key=OOD_KEY)["ContentLength"] != 3925486:
        raise ValueError("Unexpected Char C8 artifact size")
    s3.download_file(bucket, OOD_KEY, str(ood))
    if digest(ood) != OOD_SHA:
        raise ValueError("Char C8 artifact checksum mismatch")
    os.environ["SPEECHSENSE_OOD_PATH"] = str(ood)
    os.environ["SPEECHSENSE_OOD_SHA256"] = OOD_SHA
    os.environ["SPEECHSENSE_OOD_FORMAT"] = "portable-v1"
    os.environ["SPEECHSENSE_WEIGHTED_CONFIG"] = str(config)
    os.environ["SPEECHSENSE_WEIGHTED_CONFIG_SHA256"] = CONFIG_SHA
    asr = Path("/opt/speechsense/whisper-int8")
    manifest = asr/"manifest.json"
    provenance = json.loads(manifest.read_text())
    os.environ["SPEECHSENSE_ASR_BACKEND"] = "ct2-int8"
    os.environ["SPEECHSENSE_ASR_DIR"] = str(asr)
    os.environ["SPEECHSENSE_ASR_MANIFEST_SHA256"] = digest(manifest)
    os.environ["SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256"] = provenance["source_manifest_sha256"]
    result = factory()
    old = result.router.lifespan_context
    @asynccontextmanager
    async def verified(api):
        async with old(api):
            if api.state.runtime is None or api.state.asr is None:
                raise RuntimeError("Weighted demo requires verified classifiers and Whisper")
            await smoke(api)
            print("WEIGHTED_ENSEMBLE_READY", VERSION, flush=True)
            yield
    result.router.lifespan_context = verified
    return result

async def smoke(api):
    """Run only synthetic data on this private replica, once during startup."""
    import base64
    import resource
    import time
    import httpx

    headers = {"X-SpeechSense-Demo-Key": os.environ["SPEECHSENSE_DEMO_API_KEY"]}
    cases = [
        ("positive", "/v1/predict/text", {"json":{"text":"Очень понравилось, качество отличное."}}, "positive"),
        ("negative", "/v1/predict/text", {"json":{"text":"Не понравилось"}}, "negative"),
        ("neutral", "/v1/predict/text", {"json":{"text":"В комплекте кабель и инструкция. Коробка картонная."}}, "neutral"),
        ("ood", "/v1/predict/text", {"json":{"text":"def f(x): return x**2"}}, "ood"),
        ("audio-negative", "/v1/predict/audio", {"files":{"file":("synthetic.ogg",base64.b64decode(SYNTHETIC_OGG),"audio/ogg")}}, "negative"),
    ]
    rows = []
    transport = httpx.ASGITransport(app=api, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://speechsense-demo", headers=headers) as client:
        for name, path, payload, expected in cases:
            started = time.monotonic()
            try:
                reply = await client.post(path, **payload)
                value = reply.json()
                got = value.get("sentiment") or value.get("status")
                row = {"case":name, "expected":expected, "actual":got, "http":reply.status_code, "ms":round((time.monotonic()-started)*1000), "pass":reply.status_code==200 and value.get("model_version")==VERSION and got==expected}
            except Exception as exc:
                row = {"case":name, "pass":False, "exception":type(exc).__name__}
            rows.append(row)
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1)
    print("WEIGHTED_PRIVATE_SMOKE", json.dumps({"tests":rows,"peak_mib":peak}), flush=True)

SYNTHETIC_OGG = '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'

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.demo_verified_launcher:app", factory=True, host="::", port=int(os.environ.get("PORT", "8000")), access_log=False)
