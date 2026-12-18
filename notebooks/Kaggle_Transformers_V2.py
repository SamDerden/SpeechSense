#!/usr/bin/env python3
"""CLI reproduction of the guarded V2 transformer run used by Kaggle V5.

This adapter executes the pinned public runner, not notebook outputs. It does
not train unless FULL is explicitly requested and the runner accepts Gate A.
It has no Test/final-evaluation mode. Input files remain local/private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = "03d2db729314f5a54aa51b39a17a1b6fc828a64a"
DATA_SHA = "a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae"
MANIFEST_SHA = "6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61"
LARGE_REPO = "sberbank-ai/ruRoberta-large"
LARGE_REVISION = "a7f24b7854adc71f08e3b976b6dd5f7223485323"
LARGE_WEIGHTS_SHA = "39fd1e45ab63aac463ced45aa903fceb1f31b4a2aa32b1556781ab8338c5f0ce"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare_large_pin(out):
    from huggingface_hub import hf_hub_download

    weights = Path(hf_hub_download(LARGE_REPO, "model.safetensors", revision=LARGE_REVISION))
    if checksum(weights) != LARGE_WEIGHTS_SHA:
        raise ValueError("Unexpected ruRoBERTa-large SafeTensors checksum")
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / "model_revisions.json"
    revisions = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if revisions.get("large", LARGE_REVISION) != LARGE_REVISION:
        raise ValueError("The chosen output already uses a different ruRoBERTa-large revision")
    revisions["large"] = LARGE_REVISION
    temp = metadata.with_suffix(".tmp")
    temp.write_text(json.dumps(revisions, indent=2) + "\n")
    temp.replace(metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True, help=f"Clean source checkout at {REVISION}")
    parser.add_argument("--data", type=Path, required=True, help="Exact private merged_sentiment_dataset.csv.gz")
    parser.add_argument("--manifest", type=Path, required=True, help="Verified split_manifest.csv")
    parser.add_argument("--out", type=Path, required=True, help="Private output directory")
    parser.add_argument("--stage", choices=("PREFLIGHT", "FULL"), default="PREFLIGHT")
    parser.add_argument("--authorize-full", action="store_true")
    parser.add_argument("--gate-a", type=Path)
    parser.add_argument("--gate-a-sha256")
    args = parser.parse_args(argv)
    if sys.version_info[:2] != (3, 11):
        parser.error("Use the validated isolated Python 3.11 environment")
    if args.stage == "FULL" and not (args.authorize_full and args.gate_a and args.gate_a_sha256):
        parser.error("FULL requires explicit authorization and separately approved Gate A + trusted SHA-256")
    if args.stage != "FULL" and (args.authorize_full or args.gate_a or args.gate_a_sha256):
        parser.error("Authorization arguments are accepted only in FULL")
    checkout, data, manifest, out = (p.resolve() for p in (args.checkout,args.data,args.manifest,args.out))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if sha != REVISION:
        parser.error(f"Checkout must be exactly {REVISION}")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src", "requirements-kaggle.txt"],
                   cwd=checkout, check=True)
    if checksum(data) != DATA_SHA or checksum(manifest) != MANIFEST_SHA:
        parser.error("Data archive or V2 split manifest checksum does not match the reviewed input")
    env = dict(os.environ, SPEECHSENSE_DATA_PROTOCOL="V2", SPEECHSENSE_V2_MANIFEST=str(manifest))
    mode = "PREFLIGHT" if args.stage == "PREFLIGHT" else "TRANSFORMERS_ADVANCED"
    command = [sys.executable, "-u", "src/run_suite.py", "--mode", mode, "--data", str(data), "--out", str(out)]
    if args.stage == "FULL":
        gate = args.gate_a.resolve()
        import_command = (
            "import sys; sys.path.insert(0,'src'); from research_gate import require_gate;"
            "require_gate(sys.argv[1], sys.argv[2], 'A', sys.argv[3]);"
            "import torch; assert torch.cuda.is_available(), 'CUDA GPU required'"
        )
        subprocess.run([sys.executable, "-c", import_command, str(gate), args.gate_a_sha256, REVISION],
                       cwd=checkout, env=env, check=True)
        prepare_large_pin(out)
        command += ["--authorize-full", "--gate-approval", str(gate), "--gate-approval-sha256", args.gate_a_sha256]
    subprocess.run(command, cwd=checkout, env=env, check=True)


if __name__ == "__main__":
    main()
