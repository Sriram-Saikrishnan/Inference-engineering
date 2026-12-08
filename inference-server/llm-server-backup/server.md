# server.md - verified 2026-12-08
model:     NousResearch/Meta-Llama-3.1-8B
revision:  1f47e50cdbe801ad8a5174156ec3a0655108fb9f
box:       gpubox · L4 (Jarvis Labs) · driver 580.126.20 (from setup.md)
env:       torch 2.14.1 · cuda 13.0 · transformers 5.20.2 (pinned)
endpoint:  POST localhost:8000/generate · via ssh -L 8000:localhost:8000 gpubox
greedy check: "The capital of France is" -> " a city of many faces. It is"
