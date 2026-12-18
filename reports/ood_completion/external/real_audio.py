"""Real, licensed human speech in the target image, with verified Whisper CT2.

Optional deterministic acoustic stress variants are synthetic corruptions of
licensed recordings, not spontaneous long speeches or actual noisy recordings.
No raw audio, reference text, or predicted transcripts in uploaded results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
from tempfile import TemporaryDirectory
import time
import wave

import numpy as np
from server.app import load_asr


def words(text):
    return re.findall(r"[а-яёa-z0-9]+", text.lower().replace("ё", "е"))


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j-1] + (x != y)))
        row = next_row
    return row[-1]


def simple_score(recognize, item):
    started = time.monotonic()
    prediction = recognize(item["path"])
    elapsed = time.monotonic() - started
    reference = words(item["reference"])
    return {**{k: v for k, v in item.items() if k not in ("path", "reference")},
            "elapsed_seconds": elapsed, "reference_words": len(reference),
            "word_errors": edit(reference, words(prediction)),
            "empty": not bool(prediction.strip())}


def aggregate(rows):
    ref = sum(item["reference_words"] for item in rows)
    return {"n": len(rows), "empty": sum(item["empty"] for item in rows),
            "micro_wer": sum(item["word_errors"] for item in rows) / ref if ref else None,
            "rtf": sum(item["elapsed_seconds"] for item in rows) /
            sum(item["seconds"] for item in rows) if rows else None}


def decode(path):
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=45)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def write_wav(path, samples):
    clipped = (np.clip(samples, -1.0, 0.999969) * 32768).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(clipped.tobytes())


def create_stress(fixtures, directory):
    """Fixed-seed stress conditions chosen without reference to observed WER."""
    directory = Path(directory)
    rng = np.random.default_rng(20261218)
    selected = sorted(fixtures, key=lambda x: x["audio_id"])
    emitted = []

    def add(category, samples, reference, source_ids, **metadata):
        path = directory / f"{category}-{len(emitted)}.wav"
        write_wav(path, samples)
        emitted.append({"source_audio_ids": source_ids, "audio_id": path.stem,
            "path": str(path), "seconds": len(samples) / 16000,
            "reference": reference, "synthetic": True,
            "stress_category": category, "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **metadata})

    # Concatenation is synthetic long speech made from multiple human-read clips.
    parts, refs, ids = [], [], []
    total = 0
    for item in selected:
        samples = decode(item["path"])
        if total + len(samples) + 8000 > 75 * 16000:
            break
        parts.extend([samples, np.zeros(8000, dtype=np.float32)])
        total += len(samples) + 8000
        refs.append(item["reference"])
        ids.append(item["audio_id"])
        if total >= 42 * 16000:
            break
    if total < 35 * 16000 or len(ids) < 2:
        raise RuntimeError("Unable to form a >35s long-speech stress sample")
    add("long_concatenated", np.concatenate(parts), " ".join(refs), ids)

    # Real human speech plus controlled artificial white noise, 10 dB SNR.
    for item in selected[:4]:
        samples = decode(item["path"])
        rms = np.sqrt(np.mean(samples**2))
        if not rms:
            raise RuntimeError("Unexpected silent real fixture")
        noise = rng.normal(0.0, 1.0, len(samples)).astype(np.float32)
        noise *= float(rms) / 10**(10/20) / np.sqrt(np.mean(noise**2))
        mixed = samples + noise
        # Apply common gain to both signal and noise to avoid clipping / keep SNR.
        peak = np.max(np.abs(mixed))
        if peak >= 1:
            mixed *= 0.99 / peak
        add("additive_noise", mixed, item["reference"], [item["audio_id"]], snr_db=10)

    add("silence", np.zeros(32000, dtype=np.float32), "", [])
    add("noise_only", rng.normal(0, 0.02, 32000).astype(np.float32), "", [])
    return emitted


def run(args):
    os.environ.update(SPEECHSENSE_ASR_DIR=args.model,
        SPEECHSENSE_ASR_MANIFEST_SHA256=args.sha,
        SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256=args.source_sha, SPEECHSENSE_ASR_BACKEND="ct2-int8")
    started = time.monotonic()
    recognize = load_asr()
    load = time.monotonic() - started
    if recognize is None:
        raise RuntimeError("Verified ASR bundle did not load")
    fixture = Path(args.fixture)
    fixtures = json.loads(fixture.read_text())
    rows = [simple_score(recognize, item) for item in fixtures]
    summary = {"scope": "real licensed human read speech; not spontaneous or Telegram",
        "model_sha": args.sha, "source_sha": args.source_sha, **aggregate(rows),
        "load_seconds": load,
        "duration_buckets": {key: aggregate([x for x in rows if x.get("duration_bucket") == key])
            for key in ("short", "medium", "long_read") if any(x.get("duration_bucket") == key for x in rows)}}
    source_manifest = fixture.with_name("source_manifest.json")
    if source_manifest.is_file():
        summary["data_manifest"] = json.loads(source_manifest.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stress:
        with TemporaryDirectory(prefix="speechsense-asr-stress-") as directory:
            generated = create_stress(fixtures, directory)
            stress_rows = [simple_score(recognize, item) for item in generated]
        stress_stats = {key: aggregate([x for x in stress_rows if x["stress_category"] == key])
               for key in sorted({x["stress_category"] for x in stress_rows})}
        by_audio_id = {x["audio_id"]: x for x in rows}
        clean_pairs = [by_audio_id[x["source_audio_ids"][0]] for x in stress_rows
                       if x["stress_category"] == "additive_noise"]
        stress_stats["additive_noise"]["paired_clean"] = aggregate(clean_pairs)
        for key in ("silence", "noise_only"):
            stress_stats[key]["nonempty_hallucinations"] = stress_stats[key]["n"] - stress_stats[key]["empty"]
        report = {"scope": "synthetic acoustic stress; distinct from real-read WER",
                  "seed": 20261218, "scenarios": stress_stats,
                  "limitation": "No accepted OOD/sentiment artifact loaded. Downstream errors are not measured."}
        (out / "asr_synthetic_stress_summary.json").write_text(json.dumps(report, indent=2))
        (out / "asr_synthetic_stress_per_record.json").write_text(json.dumps(stress_rows, indent=2))
        print("ASR_SYNTHETIC_STRESS_SUMMARY", json.dumps(report), flush=True)
    summary["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (out / "asr_real_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "asr_real_public_per_record.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print("REAL_ASR_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("model", "sha", "source-sha", "fixture", "out"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--stress", action="store_true")
    run(parser.parse_args())
