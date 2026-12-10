# Inference-engineering

My self-study notes and working code for learning LLM inference engineering. I follow an online course, books, articles, and documents, then test every claim on rented cloud GPUs. Each module folder holds the code, the exact setup, and a record of what I measured.

## How I work

- Learn the concept from online material, then run it for real on a GPU.
- Pin the environment (library versions, model revision) so results can be repeated.
- Record the numbers I actually got.

## Modules

| Module | What I built | Status |
|---|---|---|
| [01 First LLM on a cloud GPU](module-01-first-llm/) | Llama 3.1 8B served over HTTP on a Jarvis Labs L4, reproducible from a fresh clone | Done |
| [03 KV cache and model fit](module-03-kv-cache/) | Timed cached vs uncached generation and computed the L4's memory budget: 1.9x faster at 512 tokens; 10 / 1 / 0 requests fit at 4K / 32K / 128K | Done |

## Setup I use

Windows laptop, SSH to a rented NVIDIA L4 (Jarvis Labs), tmux for sessions, SSH port forwarding to reach the server. GPU instances are destroyed after each session, so everything needed to rebuild lives in this repo.
