"""Isolated rehearsal API. Never use as the production server entry point."""
from hmac import compare_digest
import os
import re

from fastapi.responses import JSONResponse

from server.app import MAX_TEXT, create_app, load_asr, load_runtime

C8_SHA256 = "cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf"
C8_THRESHOLD = 0.2750000000000001  # Exact serialized threshold; displayed as 0.275.
DEMO_KEY_HEADER = "X-SpeechSense-Demo-Key"
DEMO_MODE_HEADER = "X-SpeechSense-Mode"
DEMO_MODE_VALUE = "private-demo"


def demo_config(env):
    if env.get("SPEECHSENSE_BACKEND_DEMO_MODE") != "1":
        raise ValueError("Private demo requires explicit backend opt-in")
    if not env.get("RAILWAY_ENVIRONMENT_NAME") or env.get("RAILWAY_SERVICE_NAME") != "speechsense-demo":
        raise ValueError("Private demo requires a separate speechsense-demo Railway service")
    if env.get("RAILWAY_PRIVATE_DOMAIN") != "speechsense-demo.railway.internal":
        raise ValueError("Expected private speechsense-demo Railway DNS")
    if env.get("RAILWAY_PUBLIC_DOMAIN") or env.get("RAILWAY_STATIC_URL"):
        raise ValueError("Public domain is forbidden for the private demo")
    if env.get("SPEECHSENSE_ASR_ONLY_ENABLED", "0") != "0":
        raise ValueError("Private demo requires full analysis; ASR-only is forbidden")
    key = env.get("SPEECHSENSE_DEMO_API_KEY", "")
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("A private demo API key of 32 random bytes in hex is required")
    return key


def load_demo_ood(path, digest, artifact_format):
    if artifact_format != "portable-v1" or digest != C8_SHA256:
        raise ValueError("Private demo allows only the pinned portable Char C8 artifact")
    from src.ood_portable import PortableOOD

    artifact = PortableOOD.load(path, C8_SHA256)
    if artifact.production_eligible or artifact.policy != "model_only" or artifact.threshold != C8_THRESHOLD:
        raise ValueError("Char C8 does not match the reviewed research policy")
    return artifact.reason


_COUNT_WORDS = frozenset("""
    раз ноль нуль один одна одно два две три четыре пять шесть семь восемь девять
    десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать
    семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят
    шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста
    пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысяч
""".split())


def demo_voice_guard(text):
    """Only rehearsal audio: fail closed on decoder loops; counting alone is OOD."""
    if len(text) > MAX_TEXT:
        return None  # The shared API owns its input-size validation.
    words = re.findall(r"[^\W_]+", text.casefold())
    for i, word in enumerate(words):
        if i >= 5 and words[i-5:i] == [word] * 5:
            return "asr_error"
        for n in range(2, 6):
            if i + 4*n > len(words):
                break
            block = words[i:i+n]
            if words[i:i+4*n] == block * 4:
                return "asr_error"
    if len(words) >= 3 and all(w.isdecimal() or w in _COUNT_WORDS for w in words):
        return "ood"
    return None


def create_demo_app():
    key = demo_config(os.environ)
    app = create_app(
        runtime_loader=lambda: load_runtime(ood_loader=load_demo_ood),
        asr_loader=lambda: load_asr(demo_repeat_guard=True),
        voice_guard=demo_voice_guard,
    )

    @app.middleware("http")
    async def require_private_demo_key(request, call_next):
        # Container liveness is intentionally generic and never runs inference.
        if request.method == "GET" and request.url.path == "/health":
            return await call_next(request)
        supplied = request.headers.get(DEMO_KEY_HEADER, "")
        if not re.fullmatch(r"[a-f0-9]{64}", supplied) or not compare_digest(supplied, key):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        response = await call_next(request)
        response.headers[DEMO_MODE_HEADER] = DEMO_MODE_VALUE
        return response

    return app
