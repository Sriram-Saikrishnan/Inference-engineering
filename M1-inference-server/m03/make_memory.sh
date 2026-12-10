#!/usr/bin/env bash
# make_memory.sh - assemble memory.md in the llm-server repo from the result files
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-/home/lab/llm-server}"
GPU="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1 | sed 's/, / | driver /')"
{
  echo "# memory.md - measured $(date +%F)"
  echo "box:            gpubox | $GPU | Jarvis Labs (from setup.md)"
  echo "model:          NousResearch/Meta-Llama-3.1-8B (revision in server.md)"
  cat "$HERE"/results/stage1_*.txt
  cat "$HERE"/results/stage234.txt
} > "$REPO/memory.md"
echo "wrote $REPO/memory.md:"
echo
cat "$REPO/memory.md"
