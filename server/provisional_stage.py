"""Technical staging on the existing isolated Railway service; never a Telegram route."""
import os
import re
from pathlib import Path

from server.asr_cpu import verify_ct2
from server.provisional_app import create_checked_app, serve_app
from server.provisional_pins import IMAGE_ROOT, OOD_SHA, SENTIMENT_MANIFEST, SENTIMENT_VERSION, model_paths

STAGE_MODE = "technical-staging-char-c8-tiny2-v1"
STAGE_ASR = IMAGE_ROOT + "/whisper-ct2"
CT2_SHA = "f42b18e0299b8f8f09190348ec462b27ebac4a37c729bde6449c77ef3ea0b3f7"
ASR_SOURCE_SHA = "93c21ba6b8c6944bc5e9835daf0448a86a51e8eccd93592ade4632c9a0e976a2"
EXACT_SERVICE = {
    "RAILWAY_PROJECT_ID": "2481b981-451d-47dc-9450-fc3f7fe79ef4",
    "RAILWAY_ENVIRONMENT_ID": "e59ef20e-a393-41ec-9fce-fc5ccbd09d6f",
    "RAILWAY_SERVICE_ID": "cdc415b6-b016-4882-8ec5-c32dcdb39dc1",
    "RAILWAY_SERVICE_NAME": "speechsense-demo",
    "RAILWAY_PRIVATE_DOMAIN": "speechsense-demo.railway.internal",
    "SPEECHSENSE_BACKEND_DEMO_MODE": "1",
    "SPEECHSENSE_ASR_ONLY_ENABLED": "0",
    "SPEECHSENSE_ASR_BACKEND": "ct2-int8",
    "SPEECHSENSE_ASR_MANIFEST_SHA256": CT2_SHA,
    "SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256": ASR_SOURCE_SHA,
    "SPEECHSENSE_OOD_FORMAT": "portable-v1",
    "SPEECHSENSE_OOD_SHA256": OOD_SHA,
    "SPEECHSENSE_MODEL_VERSION": SENTIMENT_VERSION,
    "SPEECHSENSE_MODEL_MANIFEST_SHA256": SENTIMENT_MANIFEST,
}


def validate_staging(env):
    for variable, expected in EXACT_SERVICE.items():
        if env.get(variable) != expected:
            raise ValueError(f"Technical staging configuration mismatch: {variable}")
    if env.get("RAILWAY_PUBLIC_DOMAIN") or env.get("RAILWAY_STATIC_URL"):
        raise ValueError("Technical staging forbids public ingress")
    if env.get("BOT_TOKEN"):
        raise ValueError("Technical staging receives no Telegram credentials")
    key = env.get("SPEECHSENSE_DEMO_API_KEY", "")
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Technical staging requires the existing authenticated internal key")
    return key


def create_staging_app():
    key = validate_staging(os.environ)
    verify_ct2(Path(STAGE_ASR), CT2_SHA, ASR_SOURCE_SHA)
    ood_path, sentiment_path = model_paths(IMAGE_ROOT)
    os.environ.update(SPEECHSENSE_ASR_DIR=STAGE_ASR, SPEECHSENSE_OOD_PATH=ood_path,
                      SPEECHSENSE_MODEL_DIR=sentiment_path)
    return create_checked_app(mode=STAGE_MODE, staging_key=key)


if __name__ == "__main__":
    serve_app(create_staging_app())
