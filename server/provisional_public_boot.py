"""Only the explicit private public-upload image may replace the default app binding."""
import os
from pathlib import Path

from server.provisional_pins import (
    IMAGE_ROOT, OOD_SHA, PROFILE, SENTIMENT_MANIFEST, SENTIMENT_VERSION, model_paths,
)

PUBLIC_COMPAT_MARKER = "speechsense-private-public-upload-v1"
PUBLIC_SENTINEL = ".speechsense-provisional-image"
ASR_CT2_SHA = "f42b18e0299b8f8f09190348ec462b27ebac4a37c729bde6449c77ef3ea0b3f7"
ASR_SOURCE_SHA = "93c21ba6b8c6944bc5e9835daf0448a86a51e8eccd93592ade4632c9a0e976a2"
EXACT_PUBLIC = {
    "RAILWAY_PROJECT_ID": "2481b981-451d-47dc-9450-fc3f7fe79ef4",
    "RAILWAY_ENVIRONMENT_ID": "e59ef20e-a393-41ec-9fce-fc5ccbd09d6f",
    "RAILWAY_SERVICE_ID": "00d5e16a-7043-4634-8153-7cef87f37788",
    "RAILWAY_SERVICE_NAME": "server",
    "RAILWAY_PRIVATE_DOMAIN": "server.railway.internal",
    "RAILWAY_VOLUME_MOUNT_PATH": "/models",
    "RAILWAY_RUN_UID": "10001",
    "SPEECHSENSE_ASR_ONLY_ENABLED": "1",
    "SPEECHSENSE_ASR_BACKEND": "ct2-int8",
    "SPEECHSENSE_ASR_MANIFEST_SHA256": ASR_CT2_SHA,
    "SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256": ASR_SOURCE_SHA,
}


def validate_public_image(env, uid):
    for variable, expected in EXACT_PUBLIC.items():
        if env.get(variable) != expected:
            raise ValueError(f"Existing ASR deployment identity mismatch: {variable}")
    if uid != 10001:
        raise ValueError("Existing nonroot server UID required")
    if env.get("RAILWAY_PUBLIC_DOMAIN") or env.get("RAILWAY_STATIC_URL") or env.get("BOT_TOKEN"):
        raise ValueError("Interim inference service is private and cannot receive the Telegram token")
    if env.get("SPEECHSENSE_BACKEND_DEMO_MODE", "0") != "0":
        raise ValueError("The closed demo cannot be a public-analysis backend")
    known_asr = env.get("SPEECHSENSE_ASR_DIR", "")
    directory = Path(known_asr)
    if (str(directory) != known_asr or Path("/models") not in directory.parents
            or ".." in directory.parts or directory.is_symlink()):
        raise ValueError("Whisper must remain on the existing persistent /models volume")
    return directory


def create_public_upload_app():
    marker = Path(__file__).with_name(PUBLIC_SENTINEL)
    if marker.is_symlink() or marker.read_text(encoding="utf-8").strip() != PUBLIC_COMPAT_MARKER:
        raise ValueError("Explicit private source-upload context marker missing")
    asr_dir = validate_public_image(os.environ, os.geteuid())
    from server.asr_cpu import verify_ct2

    if not asr_dir.resolve(strict=True).is_relative_to(Path("/models").resolve(strict=True)):
        raise ValueError("Whisper path escapes the current persistent volume")
    verify_ct2(asr_dir, ASR_CT2_SHA, ASR_SOURCE_SHA)
    ood_file, sentiment_directory = model_paths(IMAGE_ROOT)
    os.environ.update({
        "SPEECHSENSE_RELEASE_PROFILE": PROFILE,
        "SPEECHSENSE_PROVISIONAL_ARTIFACT_ROOT": IMAGE_ROOT,
        "SPEECHSENSE_ASR_ONLY_ENABLED": "0",
        "SPEECHSENSE_OOD_FORMAT": "portable-v1",
        "SPEECHSENSE_OOD_PATH": ood_file,
        "SPEECHSENSE_OOD_SHA256": OOD_SHA,
        "SPEECHSENSE_MODEL_DIR": sentiment_directory,
        "SPEECHSENSE_MODEL_VERSION": SENTIMENT_VERSION,
        "SPEECHSENSE_MODEL_MANIFEST_SHA256": SENTIMENT_MANIFEST,
    })
    # server.app has already defined create_app/load_runtime before reaching its last binding.
    from server.provisional_app import create_provisional_app

    return create_provisional_app()
