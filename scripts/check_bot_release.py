"""Offline release evidence validation. This command never deploys anything."""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

SHA256 = re.compile(r"[0-9a-f]{64}")
REV = re.compile(r"[0-9a-f]{40}")
ARTIFACTS = {"asr", "ood", "sentiment"}
LABELS = {"negative", "neutral", "positive", "ood"}
EXPECTED = {(route, label) for route in ("text", "voice") for label in LABELS}
EDGE_CASES = {"schedule_text", "voice_count", "truncation", "input_limits", "parallel", "recovery"}
STAGES = {"startup", "asr", "ood", "sentiment", "telegram_e2e"}


def positive_measure(value, allow_zero=False):
    return type(value) in (float, int) and math.isfinite(value) and (value >= 0 if allow_zero else value > 0)


def latency_summary(values):
    if not isinstance(values, list) or not values or not all(positive_measure(v, True) for v in values):
        raise ValueError("Measured numeric latency samples are required")
    values = sorted(values)
    rank = lambda q: values[max(0, math.ceil(len(values) * q) - 1)]
    return {"n": len(values), "p50_seconds": rank(.50), "p95_seconds": rank(.95)}


def verify(packet, phase):
    errors = []
    summary = {}
    if not isinstance(packet, dict):
        return ["evidence root must be an object"], summary
    if not REV.fullmatch(str(packet.get("revision", ""))):
        errors.append("candidate revision missing")
    artifacts = packet.get("artifacts", {})
    if not isinstance(artifacts, dict):
        return ["artifacts must be an object"], summary
    for name in sorted(ARTIFACTS):
        artifact = artifacts.get(name) or {}
        if (not isinstance(artifact, dict) or not artifact.get("version")
                or not SHA256.fullmatch(str(artifact.get("sha256", "")))
                or artifact.get("verify") != "PASS" or not artifact.get("verification_ref")):
            errors.append(f"{name}: verified exact model/version/checksum evidence missing")
    asr = artifacts.get("asr")
    if not isinstance(asr, dict) or asr.get("backend") != "whisper-small-ct2-int8":
        errors.append("ASR is not verified Whisper Small INT8")
    gates = packet.get("gates", {})
    for name in ("ood", "sentiment"):
        gate = (gates.get(name) or {}) if isinstance(gates, dict) else {}
        artifact = artifacts.get(name) if isinstance(artifacts.get(name), dict) else {}
        if (not isinstance(gate, dict) or gate.get("decision") != "PASS" or gate.get("scope") != "production"
                or gate.get("artifact_sha256") != artifact.get("sha256")
                or not gate.get("reviewer") or not gate.get("evidence_ref")):
            errors.append(f"{name}: independent production PASS tied to exact artifact missing")
    rollback = packet.get("rollback", {})
    if (not isinstance(rollback, dict) or not REV.fullmatch(str(rollback.get("prior_revision", "")))
            or rollback.get("tested") is not True or not rollback.get("evidence_ref")):
        errors.append("verified prior revision and rollback/restart evidence missing")
    if phase == "prepare":
        return errors, summary
    controlled = packet.get("controlled", {})
    if not isinstance(controlled, dict):
        return errors + ["controlled Telegram evidence missing"], summary
    if controlled.get("source") != "live_telegram" or controlled.get("scope") != "allowlisted_private":
        errors.append("controlled Telegram must be real and allowlisted")
    if controlled.get("readiness") != "READY" or controlled.get("asr_only") is not False:
        errors.append("full-service controlled readiness missing")
    if controlled.get("candidate_revision") != packet.get("revision"):
        errors.append("Telegram evidence revision does not match candidate")
    loaded = controlled.get("loaded_artifacts", {})
    for name in sorted(ARTIFACTS):
        entry = artifacts.get(name) if isinstance(artifacts.get(name), dict) else {}
        if not isinstance(loaded, dict) or not entry.get("sha256") or loaded.get(name) != entry["sha256"]:
            errors.append(f"{name}: controlled service did not prove exact loaded artifact")
    matrix = controlled.get("matrix", [])
    matrix = matrix if isinstance(matrix, list) else []
    pairs = Counter()
    for case in matrix:
        if not isinstance(case, dict):
            errors.append("malformed Telegram matrix entry")
            continue
        route, expected = case.get("route"), case.get("expected")
        if not isinstance(route, str) or not isinstance(expected, str):
            errors.append("invalid Telegram case descriptors")
            continue
        pairs[(route, expected)] += 1
        if (case.get("actual") != expected or case.get("source") != "live_telegram"
                or not positive_measure(case.get("seconds"), True) or not case.get("evidence_ref")):
            errors.append(f"{route}/{expected}: live verified result or timing missing/mismatched")
        if expected == "ood" and case.get("sentiment_present") is not False:
            errors.append(f"{route}/ood: must not contain a sentiment score")
    if set(pairs) != EXPECTED or any(n != 1 for n in pairs.values()):
        errors.append("eight distinct live text/voice cases are required")
    edges = controlled.get("edges", {})
    if not isinstance(edges, dict) or any(edges.get(x) != "PASS" for x in EDGE_CASES):
        errors.append("schedule/count/truncation/input limits/parallel/recovery coverage missing")
    performance = controlled.get("performance", {})
    performance = performance if isinstance(performance, dict) else {}
    for stage in sorted(STAGES):
        try:
            summary[stage] = latency_summary(performance.get(stage))
        except ValueError:
            errors.append(f"{stage}: measured samples missing")
    if (not positive_measure(performance.get("ram_peak_mib"))
            or not positive_measure(performance.get("cpu_peak_percent"),True)
            or type(performance.get("unexpected_errors")) is not int
            or performance["unexpected_errors"] != 0
            or type(performance.get("parallel_requests")) is not int
            or performance["parallel_requests"] < 2):
        errors.append("measured resources, concurrent requests and zero unexpected errors required")
    return errors, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "public"), required=True)
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    errors, telemetry = verify(json.loads(args.packet.read_text(encoding="utf-8")), args.phase)
    print(json.dumps({"phase": args.phase, "status": "BLOCKED" if errors else "EVIDENCE_COMPLETE",
                      "errors": errors, "latencies": telemetry}, ensure_ascii=False, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
