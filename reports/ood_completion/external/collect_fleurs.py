"""Public real Russian read speech: pinned FLEURS CC-BY-4.0 Test (Google).
No redistribution of audio/reference text; deterministic unique utterances.
Stream hashing/download, bounded on-disk Parquet, bounded audio batch memory.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

REV = "8d6448449ef85cacf10301f85c215be519e08061"
URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/ru_ru/test-00000-of-00001.parquet"
LIMIT = 1_500_000_000  # CI disk bound, not a RAM allocation


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fetch_parquet(url, destination):
    digest = hashlib.sha256()
    received = 0
    partial = destination.with_suffix(".partial")
    try:
        with urlopen(Request(url, headers={"User-Agent": "SpeechSense academic evaluation/1.1"}), timeout=90) as response:
            declared = response.headers.get("Content-Length")
            if declared and int(declared) > LIMIT:
                raise ValueError(f"Declared FLEURS size {declared} exceeds bounded download {LIMIT}")
            with partial.open("wb") as stream:
                while data := response.read(1 << 20):
                    received += len(data)
                    if received > LIMIT:
                        raise ValueError(f"FLEURS exceeds bounded download {LIMIT}")
                    digest.update(data)
                    stream.write(data)
            if received == 0 or (declared and received != int(declared)):
                raise ValueError("Empty or truncated Parquet download")
        partial.replace(destination)
        return {"url": url, "sha256": digest.hexdigest(), "bytes": received, "source_revision": REV}
    finally:
        partial.unlink(missing_ok=True)


def collect(out, work):
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    file = work / "fleurs-ru-test.parquet"
    source = fetch_parquet(URL, file)
    print("FLEURS_DOWNLOAD", json.dumps(source), flush=True)
    parquet = pq.ParquetFile(file)
    columns = parquet.schema_arrow.names
    transcription = "raw_transcription" if "raw_transcription" in columns else "transcription"
    # First pass reads only metadata. Hash ordering is independent of audio size,
    # reference text content (except eligibility), and model predictions.
    candidates = []
    offset = 0
    for batch in parquet.iter_batches(columns=["id", transcription], batch_size=128):
        for row in batch.to_pylist():
            sentence_id, reference = str(row["id"]), row[transcription]
            if reference and len(reference.split()) >= 2:
                candidates.append((h(f"speechsense-fleurs-v2:{sentence_id}|{offset}"), offset, sentence_id, reference))
            offset += 1
    chosen, seen = {}, set()
    for rank, offset, ident, ref in sorted(candidates):
        if ident in seen:
            continue
        seen.add(ident)
        chosen[offset] = (rank, ident, ref)
        if len(chosen) == 90:
            break

    # Second pass does not keep audio bytes in a list for all records.
    rows = []
    offset = 0
    for batch in parquet.iter_batches(columns=["audio"], batch_size=4):
        for row in batch.to_pylist():
            item = chosen.get(offset)
            offset += 1
            if item is None:
                continue
            rank, ident, ref = item
            data = (row["audio"] or {}).get("bytes")
            if not data:
                continue
            path = out / (h(ident)[:20] + ".wav")
            path.write_bytes(data)
            try:
                duration = float(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1", str(path)], text=True))
            except (subprocess.CalledProcessError, ValueError):
                path.unlink()
                continue
            if not 0.6 <= duration <= 25:
                path.unlink()
                continue
            duration_bucket = "short" if duration <= 5 else ("medium" if duration < 12 else "long_read")
            rows.append((rank, {"sentence_id": ident, "audio_id": path.stem,
                "reference": ref, "path": "/bench/" + path.name, "seconds": duration,
                "duration_bucket": duration_bucket, "license": "CC-BY-4.0",
                "attribution_url": "https://huggingface.co/datasets/google/fleurs",
                "audio_sha256": hashlib.sha256(data).hexdigest(),
                "source": "Google FLEURS ru_ru test", "source_revision": REV}))
    # Stratify duration without selecting on ASR performance.
    ordered = [item for _, item in sorted(rows)]
    selected = []
    for bucket in ("short", "medium", "long_read"):
        selected.extend([item for item in ordered if item["duration_bucket"] == bucket][:6])
    selected_ids = {item["sentence_id"] for item in selected}
    for item in ordered:
        if len(selected) >= 18:
            break
        if item["sentence_id"] not in selected_ids:
            selected.append(item)
            selected_ids.add(item["sentence_id"])
    if len(selected) < 10:
        raise RuntimeError(f"Insufficient eligible FLEURS recordings: {len(selected)}")
    selected_paths = {Path(item["path"]).name for item in selected}
    for path in out.glob("*.wav"):
        if path.name not in selected_paths:
            path.unlink()
    source.update({"selection_policy": "v2-id-hash-first-90; six each by duration then hash-order fill",
                   "eligible_metadata_records": len(candidates),
                   "selected_count": len(selected),
                   "duration_counts": {k: sum(item["duration_bucket"] == k for item in selected)
                                       for k in ("short", "medium", "long_read")}})
    (out / "fixture.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2))
    (out / "source_manifest.json").write_text(json.dumps(source, indent=2))
    print("FLEURS_FIXTURE", source["duration_counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    collect(args.out, args.work)
