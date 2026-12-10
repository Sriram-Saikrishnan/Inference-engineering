# measure.py - Stages 2, 3 and 4 in one model load
# usage: python measure.py          (workspace allowance 2 GB)
#        python measure.py 1.5      (choose a different allowance, in GB)
import math
import os
import subprocess
import sys

import torch

from common import PROMPT, RESULTS, cache_layers, load

ALLOWANCE_GB = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
MIB = 2 ** 20
GB = 1e9


def smi():
    q = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,name,driver_version",
         "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
    used, total, name, driver = [x.strip() for x in q.split(",")]
    return int(used), int(total), name, driver


used0, total, gpu, driver = smi()
print(f"before load   nvidia-smi used {used0} MiB of {total} MiB ({gpu}, driver {driver})")

tokenizer, model = load()

# ---- Stage 3 (part 1): residents right after the load --------------------
used_load, _, _, _ = smi()
free_b, cap_b = torch.cuda.mem_get_info()
print(f"after load    nvidia-smi used {used_load} MiB  (= weights + runtime)")
print(f"mem_get_info  free {free_b / MIB:.0f} MiB, capacity {cap_b / MIB:.0f} MiB")
print(f"cross-check   capacity - nvidia-smi used = {total - used_load} MiB  vs  free {free_b / MIB:.0f} MiB"
      f"  (diff {abs((total - used_load) - free_b / MIB):.0f} MiB)")
print(f"torch         allocated {torch.cuda.memory_allocated() / GB:.2f} GB | reserved {torch.cuda.memory_reserved() / GB:.2f} GB")

# ---- Stage 2: the price of a token, from real tensors ---------------------
enc = tokenizer(PROMPT, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model(**enc, use_cache=True)
cache = out.past_key_values
keys = cache_layers(cache)
k = keys[0]                                   # [1, kv_heads, seq, head_dim]
layers = len(keys)
print(f"\n{type(cache).__name__} {layers} layers")
print(k.shape, k.dtype)
per_token = 2 * layers * k.shape[1] * k.shape[3] * k.element_size()
print(f"per token: 2 x {layers} layers x {k.shape[1]} kv heads x {k.shape[3]} dims x "
      f"{k.element_size()} bytes = {per_token} bytes per token")

used_fwd, _, _, _ = smi()
print(f"after one forward pass, nvidia-smi used {used_fwd} MiB (runtime grew {used_fwd - used_load} MiB)")

# ---- Stage 3 (part 2): the budget ----------------------------------------
capacity = total * MIB
residents = used_load * MIB
allowance = ALLOWANCE_GB * GB
budget = capacity - residents - allowance
print(f"\ncapacity {capacity / GB:.2f} GB - residents {residents / GB:.2f} GB - allowance {ALLOWANCE_GB} GB"
      f" = budget {budget / GB:.2f} GB")

# ---- Stage 4: the envelope -------------------------------------------------
max_ctx = model.config.max_position_embeddings
rows = []
for ctx in (4096, 32768, max_ctx):
    per_req = ctx * per_token
    fits = max(0, math.floor(budget / per_req))
    label = f"{ctx // 1024}K"
    rows.append(f"{label} -> {fits} req")
    print(f"{label:>5} context: {per_req / GB:6.2f} GB per request -> {fits} requests fit")
one_req_max = math.floor(budget / per_token)
print(f"largest single request that fits: {one_req_max:,} tokens of context")

lines = [
    f"cache/token:    {per_token} bytes  (2 x {layers} x {k.shape[1]} x {k.shape[3]} x {k.element_size()}, from real shapes)",
    f"weights+rt:     {used_load:,} MiB (~{residents / GB:.1f} GB, nvidia-smi after load)   "
    f"capacity: {total:,} MiB (~{capacity / GB:.1f} GB)   allowance: {ALLOWANCE_GB:g} GB   budget: ~{budget / GB:.1f} GB",
    f"cross-check:    mem_get_info free {free_b / MIB:,.0f} MiB vs capacity - used {total - used_load:,} MiB",
    f"envelope:       {' | '.join(rows)}   (one request max ~{one_req_max // 1000}K tokens)",
]
os.makedirs(RESULTS, exist_ok=True)
out_path = os.path.join(RESULTS, "stage234.txt")
with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nfor memory.md (saved to %s):" % out_path)
print("\n".join(lines))
