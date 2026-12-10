#!/usr/bin/env bash
cd "$(dirname "$0")"
export HF_HOME=/home/lab/hf-cache
export PYTHONDONTWRITEBYTECODE=1
source .venv/bin/activate
uvicorn serve:app --port 8000
