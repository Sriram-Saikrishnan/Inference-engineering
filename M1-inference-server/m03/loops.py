# loops.py - Stage 1: time ONE loop in its own fresh process
# usage: python loops.py uncached 512    |    python loops.py cached 512
import json
import os
import sys
import time

import torch

from common import PROMPT, RESULTS, load, sync

mode = sys.argv[1]
n = int(sys.argv[2])
assert mode in ("uncached", "cached"), "mode must be uncached or cached"

tokenizer, model = load()


def step_uncached(seq, past):
    # 02.01: the whole sequence goes through the model on every step
    out = model(input_ids=seq, use_cache=False)
    return out.logits[0, -1].argmax(), None


def step_cached(seq, past):
    if past is None:
        out = model(input_ids=seq, use_cache=True)                      # prefill
    else:
        out = model(input_ids=seq[:, -1:], past_key_values=past,
                    use_cache=True)                                     # decode
    return out.logits[0, -1].argmax(), out.past_key_values


step = step_uncached if mode == "uncached" else step_cached


def generate(prompt, max_new_tokens):
    seq = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    prompt_len = seq.shape[1]
    past, times = None, []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            sync()
            t0 = time.perf_counter()
            next_id, past = step(seq, past)
            sync()
            times.append(time.perf_counter() - t0)
            if next_id.item() == tokenizer.eos_token_id:   # 02.04: stop token
                break
            seq = torch.cat([seq, next_id.view(1, 1)], dim=1)
    ids = seq[0, prompt_len:].tolist()
    return tokenizer.decode(seq[0], skip_special_tokens=True), ids, times


# Throwaway warm-up (also the lesson check: should print "... a city of many")
text, _, _ = generate(PROMPT, 4)
print("warm-up (4 tokens):", repr(text), flush=True)

# The timed run
text, ids, times = generate(PROMPT, n)
total = sum(times)
print(f"\n{mode} {n}: {len(times)} steps, total {total:.2f} s, {len(times) / total:.1f} tok/s")
print("step  1 (first)  : %.1f ms" % (times[0] * 1e3))
for i in sorted({len(times) // 4, len(times) // 2, 3 * len(times) // 4, len(times)}):
    if i > 1:
        print("step %4d        : %.1f ms" % (i, times[i - 1] * 1e3))
print("text:", repr(text[:200]) + ("..." if len(text) > 200 else ""))

os.makedirs(RESULTS, exist_ok=True)
path = os.path.join(RESULTS, f"{mode}_{n}.json")
with open(path, "w") as f:
    json.dump({"mode": mode, "n": n, "text": text, "ids": ids, "times": times}, f)
print("saved", path)
