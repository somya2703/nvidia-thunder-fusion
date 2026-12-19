#!/usr/bin/env bash
# Build, test, benchmark, profile. Stops at the first failure; nothing is skipped silently.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# A sourced ROS 2 environment leaks PYTHONPATH and pytest plugins into the venv.
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

[ -d .venv ] || { echo "[ERROR] no .venv. Run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"; exit 1; }
source .venv/bin/activate

OUT=results_summary
RUNS=${RUNS:-3}
rm -rf "$OUT"; mkdir -p "$OUT"

echo "[1/5] Environment"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
nvcc --version | tail -2 | tee "$OUT/nvcc.txt"
powerprofilesctl get 2>/dev/null | sed 's/^/power profile: /' || echo "power profile: unknown"

echo "[2/5] Build kernel and run tests (benchmarks only run if these pass)"
python -m pytest -q thunder_fusion/tests | tee "$OUT/test_log.txt"

echo "[3/5] Benchmarks: $RUNS runs, one process per batch size (strict FP32, then TF32)"
for mode in fp32 tf32; do
  flag=""; [ "$mode" = tf32 ] && flag="--tf32"
  for i in $(seq 1 "$RUNS"); do
    for b in 1 8; do
      python -m thunder_fusion.benchmarks.bench $flag --compile --batches $b \
        --out "$OUT/bench_${mode}_bs${b}_run${i}.json" 2>&1 | grep -v "^W[0-9]" | tee -a "$OUT/bench_log.txt"
    done
  done
done

echo "[4/5] Profile and traffic"
for b in 8 1; do
  python -m thunder_fusion.benchmarks.profile_ops --batch $b 2>&1 | grep -v "^W[0-9]" | tee "$OUT/ops_bs$b.txt"
done

echo "[5/5] Tables"
python scripts/make_tables.py "$OUT" | tee "$OUT/tables.md"
echo "Done. Review $OUT/tables.md, then copy the files you want to keep into reference_results/."
