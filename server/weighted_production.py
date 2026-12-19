"""Opt-in boot factory for the existing private production inference service."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from server.weighted import VERSION, load_config, load_member, weighted
from server.weighted_archive import ARCHIVE_SHA, CONFIG_SHA, KEY, SIZE, digest, unpack

OOD_KEY = "speechsense-char-c8-verified.json"
OOD_SHA = "cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf"
ASR_DIR = Path("/opt/speechsense/whisper-int8")
ASR_CT2_SHA = "f42b18e0299b8f8f09190348ec462b27ebac4a37c729bde6449c77ef3ea0b3f7"
ASR_SOURCE_SHA = "93c21ba6b8c6944bc5e9835daf0448a86a51e8eccd93592ade4632c9a0e976a2"
IDENTITY = {
    "RAILWAY_PROJECT_ID": "2481b981-451d-47dc-9450-fc3f7fe79ef4",
    "RAILWAY_ENVIRONMENT_ID": "e59ef20e-a393-41ec-9fce-fc5ccbd09d6f",
    "RAILWAY_SERVICE_ID": "00d5e16a-7043-4634-8153-7cef87f37788",
    "RAILWAY_SERVICE_NAME": "server",
    "RAILWAY_PRIVATE_DOMAIN": "server.railway.internal",
}

def accepted_ood_pin(env, uid):
    if uid != 10001 or any(env.get(k) != v for k, v in IDENTITY.items()):
        raise ValueError("Unexpected deployment identity or ASR-only mode")
    if any(env.get(k) for k in ("RAILWAY_PUBLIC_DOMAIN", "RAILWAY_STATIC_URL", "BOT_TOKEN")) or env.get("SPEECHSENSE_BACKEND_DEMO_MODE", "0") != "0":
        raise ValueError("Dedicated private production inference service required")
    if env.get("SPEECHSENSE_WEIGHTED_PUBLIC_PROFILE") != "weighted-top3-char-c8-interim-v1":
        raise ValueError("Explicit interim Weighted Top-3 production profile required")
    return OOD_KEY, OOD_SHA

def fetch(s3, bucket, key, path, sha, *, size=None):
    n = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
    if not 0 < n <= (size if size is not None else 128 * 1024**2) or (size is not None and n != size):
        raise ValueError("Unexpected private artifact size")
    s3.download_file(bucket, key, str(path))
    if path.stat().st_size != n or digest(path) != sha:
        raise ValueError("Private artifact checksum mismatch")

def app():
    env = os.environ
    key_ood, sha_ood = accepted_ood_pin(env, os.geteuid())
    import boto3
    from botocore.config import Config
    from server.app import Runtime, create_app, load_asr, verify_model_manifest
    from src.ood_portable import PortableOOD
    s3 = boto3.client("s3", endpoint_url=env["SPEECHSENSE_MODEL_BUCKET_ENDPOINT"],
                      region_name=env["SPEECHSENSE_MODEL_BUCKET_REGION"],
                      aws_access_key_id=env["SPEECHSENSE_MODEL_BUCKET_KEY"],
                      aws_secret_access_key=env["SPEECHSENSE_MODEL_BUCKET_SECRET"],
                      config=Config(s3={"addressing_style":"path"}, connect_timeout=10,
                                    read_timeout=60, retries={"max_attempts":2, "mode":"standard"}))
    bucket = env["SPEECHSENSE_MODEL_BUCKET_NAME"]
    # Temp bytes are cleaned during graceful shutdown and on failed startup.
    with TemporaryDirectory(prefix="speechsense-public-boot-") as directory:
        root = Path(directory)
        ood_path = root / "ood.json"
        fetch(s3, bucket, key_ood, ood_path, sha_ood, size=3925486)
        artifact = PortableOOD.load(ood_path, sha_ood)
        if artifact.production_eligible or artifact.policy != "model_only" or artifact.threshold != 0.2750000000000001:  # Exact serialized C8 threshold.
            raise ValueError("Wrong pinned interim OOD policy")
        reason = artifact.reason
        archive = root / "ensemble.tar"
        fetch(s3, bucket, KEY, archive, ARCHIVE_SHA, size=SIZE)
        configuration = unpack(archive, root)
        archive.unlink()
        rows = load_config(configuration, CONFIG_SHA)
        for directory, manifest_sha, version in rows:
            verify_model_manifest(directory, manifest_sha, version)
        models = [load_member(row[0]) for row in rows]
    env.update(SPEECHSENSE_ASR_ONLY_ENABLED="0", SPEECHSENSE_ASR_DIR=str(ASR_DIR), SPEECHSENSE_ASR_BACKEND="ct2-int8",
               SPEECHSENSE_ASR_MANIFEST_SHA256=ASR_CT2_SHA, SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256=ASR_SOURCE_SHA)
    runtime = Runtime(lambda text: weighted(fn(text) for fn in models),
                      lambda text: reason(text) is not None, VERSION, None,
                      (0.,0.,0.), reason, sha_ood, CONFIG_SHA, "portable-v1-"+sha_ood[:12])
    # Pass a loader rather than a preconstructed Runtime so stock lifespan also loads ASR.
    result = create_app(runtime_loader=lambda: runtime, asr_loader=load_asr)
    lifespan = result.router.lifespan_context
    @asynccontextmanager
    async def require_all_models(api):
        async with lifespan(api):
            if api.state.runtime is not runtime or api.state.asr is None:
                raise RuntimeError("Three-component startup verification failed")
            yield
    result.router.lifespan_context = require_all_models
    return result
