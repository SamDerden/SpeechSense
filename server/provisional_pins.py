PROFILE = "public-provisional-char-c8-tiny2-v1"
HEADER = "X-SpeechSense-Mode"
ROOT = "/models/" + PROFILE
IMAGE_ROOT = "/app/private-provisional-models/" + PROFILE


def model_paths(root):
    if root not in (ROOT, IMAGE_ROOT):
        raise ValueError("Unsupported interim artifact root")
    return root + "/ood-char-c8.json", root + "/sentiment"
OOD_SHA = "cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf"
OOD_THRESHOLD = 0.2750000000000001
SENTIMENT_VERSION = "temporary-seara-rubert-tiny2-ad9be386"
SENTIMENT_MANIFEST = "e5243fb05f0695388b39bdce8abdef7877b24f89ee26d7adbc5e31db5cc03c08"
ASR_VERSION = "whisper-small-973afd2-ct2-int8"
