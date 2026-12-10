# Module 01: First LLM on a cloud GPU (llm-server)

A minimal, reproducible GPU inference server for **Llama 3.1 8B (base)**, built with FastAPI and Hugging Face Transformers. It is deliberately naive: one model, one GPU, one request at a time. It serves as a baseline for later benchmarking and for comparison against real inference engines.

## Context

This is the result of **running my first LLM on a rented cloud GPU**, Module 01 of a self-study inference-engineering course. I did it on a Jarvis Labs L4 instance, driven from a Windows laptop over SSH: set up the box, download the model, load and generate, watch GPU memory and utilization, serve it over HTTP, then prove the whole thing rebuilds from a fresh clone. The aim was a repeatable result, not speed.

## What it does

- Loads `NousResearch/Meta-Llama-3.1-8B` in BF16 onto the GPU at startup.
- `POST /generate` returns the full greedy continuation as JSON.
- `POST /stream` streams the continuation as plain text, token by token.
- Decoding is greedy (`do_sample=False`), so the same prompt gives the same output on the same setup.
- A lock admits one generation at a time. Concurrent callers wait in line.

## Verified setup

| Item | Value |
|---|---|
| Date verified | 2026-12-08 |
| GPU | NVIDIA L4, 24 GB (23034 MiB), compute capability 8.9 |
| Driver | 580.126.20 |
| torch | 2.14.1 (CUDA 13.0 runtime) |
| transformers | 5.20.2 |
| Python | 3.10 |
| Model revision | `1f47e50cdbe801ad8a5174156ec3a0655108fb9f` |
| Weights | 16,060,522,496 bytes, 291 tensors (about 16.06 GB in memory) |
| Speed | about 16 tokens/s at 256 new tokens (single stream) |

Greedy check on this setup:

```
prompt:        "The capital of France is"   (max_new_tokens = 8)
continuation:  " a city of many faces. It is"
```

It is not " Paris": this is a base model that continues text. Output on other GPUs may differ in late tokens because of small numeric differences. Record your own value.

## Files

| File | Purpose |
|---|---|
| `serve.py` | The server: loads tokenizer and model, defines `/generate` and `/stream`. |
| `run.sh` | Starts the server. Sets `HF_HOME`, activates `.venv`, runs uvicorn on port 8000. |
| `requirements.txt` | Pinned Python dependencies (output of `pip freeze`). |
| `.gitignore` | Ignores `.venv/`. |
| `server.md` | Record of what ran where, with the greedy check. |
| `req.json`, `req2.json` | Sample request bodies for `curl -d "@req.json"`. |

The model weights are not in this repository. They download from the Hugging Face Hub.

## Quick start (Linux box with an NVIDIA GPU)

You need about 16 GB of free GPU memory for the weights plus headroom, and about 16 GB of disk for the download. Run these on the GPU machine.

```bash
git clone <this-repo-url> Inference-engineering && cd Inference-engineering/m01
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the model (about 16 GB, ungated mirror, no login needed)
export HF_HOME=/home/lab/hf-cache      # must match the path in run.sh
hf download NousResearch/Meta-Llama-3.1-8B --exclude "original/*"

./run.sh
```

Wait for `Application startup complete.` The server listens on `127.0.0.1:8000` only.

`run.sh` hardcodes `HF_HOME=/home/lab/hf-cache`. Change it there if your cache lives elsewhere.

## Calling it

The server binds to localhost on purpose. From your own machine, open an SSH tunnel first:

```bash
ssh -N -L 8000:localhost:8000 <your-ssh-alias>
```

Then call it (Linux/macOS):

```bash
curl -s localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_new_tokens": 8}'
```

Expected:

```json
{"text":"The capital of France is a city of many faces. It is"}
```

Streaming (`-N` disables curl's buffering):

```bash
curl -N localhost:8000/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_new_tokens": 64}'
```

**Windows PowerShell:** type `curl.exe` (plain `curl` is a different command), and put the JSON in a file to avoid quoting problems:

```powershell
Set-Content -Encoding ascii req.json '{"prompt": "The capital of France is", "max_new_tokens": 8}'
curl.exe -s localhost:8000/generate -H "Content-Type: application/json" -d "@req.json"
```

### Request body

| Field | Type | Default | Meaning |
|---|---|---|---|
| `prompt` | string | required | Text to continue |
| `max_new_tokens` | int | 64 | Maximum tokens to generate |

The response from `/generate` echoes the prompt followed by the generated text.

## Reproducibility notes

- Pin the model revision for a true lock: pass `revision="1f47e50cdbe801ad8a5174156ec3a0655108fb9f"` to both `from_pretrained` calls. Without it, `main` is resolved, so the hash in `server.md` only detects a moved artifact.
- If torch was installed from a PyTorch index URL (a `+cuXXX` suffix in `requirements.txt`), put the matching `--index-url` line at the top of `requirements.txt`, or PyPI cannot resolve it.
- The cold-start test: fresh clone, fresh venv from `requirements.txt`, `./run.sh`, then the greedy check above. It must reproduce the same continuation.

## Limits (by design)

- One request at a time; no batching, queueing, admission control, authentication, retries or metrics.
- Greedy decoding only; the request body has no sampling parameters.
- No sharing of weight reads across users, which is what real inference engines add.
- Localhost binding only; use an SSH tunnel to reach it.