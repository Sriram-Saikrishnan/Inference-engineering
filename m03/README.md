# Module 03: Cached vs uncached generation and model fit

I measured what the KV cache saves in time, what it costs in memory, and how many requests fit on one GPU.

**Setup:** Llama 3.1 8B (BF16) on one NVIDIA L4 (24 GB), Jarvis Labs, transformers 5.20.2, torch 2.14.1.

![Time per token, with vs without KV cache](Inference-engineering/m03/results/step_times_l4.png)

## Results

| Measurement | Result |
| --- | --- |
| 32 tokens, uncached vs cached | 2.21 s vs 1.99 s (1.1x, near tie) |
| 512 tokens, uncached vs cached | 62.0 s vs 32.0 s (1.9x) |
| Step time at 512 tokens | uncached grows 65 ms to 196 ms; cached flat at ~62 ms |
| KV cache per token | 131,072 bytes (2 x 32 layers x 8 KV heads x 128 dims x 2 bytes) |
| Weights + runtime after load | 15,514 MiB |
| KV budget (2 GB headroom) | ~5.9 GB |
| Requests that fit at 4K / 32K / 128K | 10 / 1 / 0 |
| Longest single request | ~45K tokens |

![KV cache per request vs context length](Inference-engineering/m03/results/kv_cache_l4.png)

## What I learnt

- At short lengths, each decode step is limited by streaming 16 GB of weights, so the cache barely helps. Its benefit grows with sequence length.
- Without a cache, every step reprocesses the whole sequence, so step time keeps rising. With a cache, step time stays flat.
- KV memory, not the weights, sets concurrency. In BF16 on an L4, the model cannot serve even one request at its advertised 128K context.

## Files

| File | Purpose |
| --- | --- |
| `loops.py` | Times one loop (`uncached` or `cached`) in a fresh process |
| `compare.py` | Compares totals, text and step shape for one length |
| `measure.py` | Per-token KV price, memory budget and envelope |
| `make_memory.sh` | Assembles [`../memory.md`](../memory.md) from the results |
| `results/` | Raw timings and the lines that go into `memory.md` |

## Run it

```bash
python loops.py uncached 512 && python loops.py cached 512 && python compare.py 512
python measure.py            # optional: allowance in GB, default 2
./make_memory.sh
```