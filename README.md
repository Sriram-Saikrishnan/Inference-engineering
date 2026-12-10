# Inference-engineering

My self-study notes and working code for learning LLM inference engineering. I follow an online course, books, articles, and documents, then test every claim on rented cloud GPUs. Each module folder holds the code, the exact setup, and a record of what I measured.

## How I work

- Learn the concept from online material, then run it for real on a GPU.
- Pin the environment (library versions, model revision) so results can be repeated.
- Record the numbers I actually got, not the numbers the material promises.

## Modules

| Module | What I built | Key result | Status |
|---|---|---|---|
| [m01: First LLM on a cloud GPU](m01/) | A minimal FastAPI + Transformers server for Llama 3.1 8B (BF16) on a Jarvis Labs L4, with `/generate` and `/stream`, reproducible from a fresh clone | ~16 tokens/s single stream; greedy check `"The capital of France is"` -> `" a city of many faces. It is"` | Done |
| [m03: KV cache and model fit](m03/) | Timed cached vs uncached generation and worked out the L4's KV-cache memory budget | 1.9x faster at 512 tokens; 10 / 1 / 0 requests fit at 4K / 32K / 128K context | Done |

Each module has its own README with the full setup, how to run it, and what I learnt.

## Repository layout

```
Inference-engineering/
├── README.md          # this file
├── setup.md           # verified GPU box + laptop environment (shared by all modules)
├── memory.md          # measured KV-cache / memory record (written by m03/make_memory.sh)
├── requirements.txt   # laptop-side Python env (CPU torch), used for the root .venv
├── m01/               # Module 01: llm-server (serve.py, run.sh, pinned GPU requirements, req*.json)
└── m03/               # Module 03: KV-cache timing and memory-fit scripts + results/
```

## Common files

| File | What it holds |
|---|---|
| [`setup.md`](setup.md) | The GPU box (NVIDIA L4, driver, torch/CUDA versions), the laptop env, and the verified SSH port-forward |
| [`memory.md`](memory.md) | Measured numbers from m03: cached vs uncached timings, KV bytes per token, memory budget, request envelope |
| [`requirements.txt`](requirements.txt) | Pinned laptop dependencies. Each module that runs on the GPU has its own pinned `requirements.txt` |

## Setup I use

Windows laptop, SSH to a rented NVIDIA L4 (Jarvis Labs), tmux for sessions, SSH port forwarding to reach the server. GPU instances are destroyed after each session, so everything needed to rebuild lives in this repo.

```bash
# On the GPU box
git clone <this-repo-url> Inference-engineering
cd Inference-engineering/m01
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run.sh

# On the laptop
ssh -N -L 8000:localhost:8000 gpubox
curl.exe -s localhost:8000/generate -H "Content-Type: application/json" -d "@m01/req.json"
```

See [`m01/README.md`](m01/README.md) for the model download and full details.
