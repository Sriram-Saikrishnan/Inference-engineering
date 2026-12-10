# memory.md - measured 2026-12-10
box:            gpubox | NVIDIA L4 | driver 595.58.03 | Jarvis Labs (from setup.md)
model:          NousResearch/Meta-Llama-3.1-8B (revision in server.md)
uncached 32:   2.21 s   cached 32: 1.99 s   (1.1x, L4)   same text: yes
steps 32:      uncached grow 1.1x (early 65 ms -> late 72 ms) | cached flat after the prefill step (1.00x)
uncached 512:   62.00 s   cached 512: 31.99 s   (1.9x, L4)   same text: no, diverged at generated token 47 of 512
steps 512:      uncached grow 2.7x (early 65 ms -> late 178 ms) | cached flat after the prefill step (1.01x)
cache/token:    131072 bytes  (2 x 32 x 8 x 128 x 2, from real shapes)
weights+rt:     15,514 MiB (~16.3 GB, nvidia-smi after load)   capacity: 23,034 MiB (~24.2 GB)   allowance: 2 GB   budget: ~5.9 GB
cross-check:    mem_get_info free 7,051 MiB vs capacity - used 7,520 MiB
envelope:       4K -> 10 req | 32K -> 1 req | 128K -> 0 req   (one request max ~44K tokens)
env:            Python 3.10, torch 2.14.1 (cu130), transformers 5.20.2 (fresh install, not M1 pins)
capacity note:  CUDA sees 22,565 MiB (driver holds 469 MiB); strict budget ~5.4 GB, envelope unchanged, one request max ~41K tokens
divergence:     uncached vs cached text split at generated token 47 of 512 (BF16 numerics)
