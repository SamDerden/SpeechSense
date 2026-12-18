"""Owner-approved interim Telegram release; never changes the standard quality gate."""
from contextlib import asynccontextmanager
import os
import re

from server.app import create_app, load_asr, load_runtime
from server.voice_guard import guarded_voice_transcript
from src.ood_portable import PortableOOD

PROFILE = "public-provisional-char-c8-tiny2-v1"
HEADER = "X-SpeechSense-Mode"
ROOT = "/models/" + PROFILE
OOD_SHA = "cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf"
OOD_THRESHOLD = 0.2750000000000001
SENTIMENT_VERSION = "temporary-seara-rubert-tiny2-ad9be386"
SENTIMENT_MANIFEST = "e5243fb05f0695388b39bdce8abdef7877b24f89ee26d7adbc5e31db5cc03c08"
ASR_VERSION = "whisper-small-973afd2-ct2-int8"


def validate_profile(env):
    exact = {
        "SPEECHSENSE_RELEASE_PROFILE": PROFILE,
        "RAILWAY_SERVICE_NAME": "server",
        "RAILWAY_PRIVATE_DOMAIN": "server.railway.internal",
        "SPEECHSENSE_ASR_ONLY_ENABLED": "0",
        "SPEECHSENSE_ASR_BACKEND": "ct2-int8",
        "SPEECHSENSE_OOD_FORMAT": "portable-v1",
        "SPEECHSENSE_OOD_PATH": ROOT + "/ood-char-c8.json",
        "SPEECHSENSE_OOD_SHA256": OOD_SHA,
        "SPEECHSENSE_MODEL_DIR": ROOT + "/sentiment",
        "SPEECHSENSE_MODEL_VERSION": SENTIMENT_VERSION,
        "SPEECHSENSE_MODEL_MANIFEST_SHA256": SENTIMENT_MANIFEST,
    }
    for variable, expected in exact.items():
        if env.get(variable) != expected:
            raise ValueError(f"Provisional release configuration mismatch: {variable}")
    if env.get("RAILWAY_PUBLIC_DOMAIN") or env.get("RAILWAY_STATIC_URL"):
        raise ValueError("The inference API must remain private to Railway")
    if env.get("SPEECHSENSE_BACKEND_DEMO_MODE", "0") != "0":
        raise ValueError("Private demo configuration cannot serve public traffic")
    if not env.get("SPEECHSENSE_ASR_DIR", "").startswith("/models/"):
        raise ValueError("Verified ASR must be present on the persistent model volume")
    for key in ("SPEECHSENSE_ASR_MANIFEST_SHA256", "SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256"):
        if not re.fullmatch(r"[a-f0-9]{64}", env.get(key, "")):
            raise ValueError(f"Missing verified ASR digest: {key}")


def load_provisional_ood(path, digest, artifact_format):
    if artifact_format != "portable-v1" or digest != OOD_SHA:
        raise ValueError("Provisional release admits only the pinned Char C8")
    artifact = PortableOOD.load(path, OOD_SHA)
    if artifact.production_eligible or artifact.policy != "model_only" or artifact.threshold != OOD_THRESHOLD:
        raise ValueError("Provisional OOD policy does not match the approved artifact")
    return artifact.reason


def create_provisional_app():
    validate_profile(os.environ)
    expected_asr = (ASR_VERSION, os.environ["SPEECHSENSE_ASR_MANIFEST_SHA256"])
    app = create_app(
        runtime_loader=lambda: load_runtime(ood_loader=load_provisional_ood),
        asr_loader=lambda: load_asr(demo_repeat_guard=True),
        voice_guard=guarded_voice_transcript,
    )
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def require_all_models(application):
        async with inner(application):
            state = application.state
            runtime = state.runtime
            if (runtime is None or runtime.model_version != SENTIMENT_VERSION
                    or runtime.sentiment_artifact_sha != SENTIMENT_MANIFEST
                    or runtime.ood_artifact_sha != OOD_SHA
                    or getattr(state.asr, "loaded_identity", None) != expected_asr
                    or state.asr_only_enabled):
                raise RuntimeError("Provisional release failed all-model readiness; keep ASR-only deploy")
            yield

    app.router.lifespan_context = require_all_models

    @app.middleware("http")
    async def identify_provisional_release(request, call_next):
        response = await call_next(request)
        response.headers[HEADER] = PROFILE
        return response

    return app

def main():
    """Bind the Railway private IPv4/IPv6 transport before starting the ASGI server."""
    import socket
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    app = create_provisional_app()
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        listener.bind(("::", port))
        listener.listen(128)
        listener.setblocking(False)
        uvicorn.Server(uvicorn.Config(app, port=port, access_log=False, lifespan="on")).run(sockets=[listener])


if __name__ == "__main__":
    main()
