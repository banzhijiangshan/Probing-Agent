#!/usr/bin/env bash
# Run inside an isolated Linux container with exactly two allocated Ascend devices.
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")/../.." && pwd)
export MODE="${1:-paired0}"
case "$MODE" in paired0|paired1) ;; *) echo "usage: bash run.sh [paired0|paired1]" >&2; exit 2 ;; esac
export PYTHONPATH="$base${PYTHONPATH:+:$PYTHONPATH}"
export PROBING=0 PROBING_VM_TRACER=0 PROBING_MCP_ALLOW_WRITE=0
export PROBING_PORT="${PROBING_PORT:-18216}" PROBING_ADVERTISE_ADDR=127.0.0.1
export PROBING_MCP_URL="http://127.0.0.1:$PROBING_PORT/mcp"
export PHASE=sql
JOB_SCOPE=$(cat /proc/sys/kernel/random/uuid)
export JOB_SCOPE
work=$(mktemp -d /tmp/probing-sample.XXXXXXXX)
echo "Output directory $work"
cd "$work"
mkdir -m 700 traces
python3 - <<'PY'
from pathlib import Path
import torch, torch_npu
if torch.npu.device_count() != 2:
    raise RuntimeError("provide exactly two allocated NPUs in the container")
Path("text").write_bytes(b"Distributed training with read-only observation.\n" * 32768)
PY
PROBING=2 timeout -k 6 300 bash "$base/agent_research/v11/sql_job.sh" \
    torchrun --standalone --nproc-per-node=2 "$base/examples/ascend/train.py" >ddp.log 2>&1 &
job=$!
cleanup() {
    kill "$job" 2>/dev/null || true
    wait "$job" 2>/dev/null || true
    tail -40 ddp.log >&2
}
trap cleanup EXIT
timeout -k 4 260 python3 -u "$base/examples/ascend/control.py" "$job" | tee decisions.log
wait "$job"
trap - EXIT
grep 'PROOF' ddp.log
test "$(grep -c '^CASE ' decisions.log)" -eq 10
