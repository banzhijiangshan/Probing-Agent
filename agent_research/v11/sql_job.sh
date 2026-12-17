#!/usr/bin/env bash
# Use only when the job supplies its own stage data and does not need VM tracing.
set -eu
export PROBING_VM_TRACER="${PROBING_VM_TRACER:-0}"
exec "$@"
