#!/usr/bin/env bash
# Run from the unchanged, dependency-installed SpeechSense checkout.
set -euo pipefail
CODE=03d2db729314f5a54aa51b39a17a1b6fc828a64a
STAGE="${1:?Supply the previously staged input directory}"
OUT="${2:?Supply a separate absolute output directory for this run}"
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD -- src requirements-kaggle.txt
export SPEECHSENSE_DATA_PROTOCOL=V2 SPEECHSENSE_V2_MANIFEST="$STAGE/split_manifest.csv"
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
PYTHONPATH=src python -c 'from research_gate import require_gate; import sys; require_gate(sys.argv[1], sys.argv[2], "A", sys.argv[3])' "$STAGE/gate_a.json" 1972793ac9370518ef83a9cd1346fa42a5f580174a9eb828be67e00a8a7e6450 "$CODE"
args=(--data "$STAGE/merged_sentiment_dataset.csv.gz" --out "$OUT" --model sentiment --technique baseline --seed 42 --revision 2d4b5fc431489a87ca4e44b842d904058706e8d4 --batch 4 --accumulation 4 --learning-rate 2e-5 --epochs 3 --max-length 128 --scheduler cosine --periodic-checkpoint-steps 2500)
if test ! -f "$OUT/complete.json"; then python src/transformer_runner.py "${args[@]}"; fi
python src/transformer_runner.py "${args[@]}" --verify-only
