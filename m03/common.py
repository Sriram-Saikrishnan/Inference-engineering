# common.py - shared loader for the Module 03 lab scripts
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("LAB_MODEL", "NousResearch/Meta-Llama-3.1-8B")
DEVICE = os.environ.get("LAB_DEVICE", "cuda")
PROMPT = "The capital of France is"
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load():
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto", device_map=DEVICE)
    model.eval()
    print(f"loaded {MODEL_ID} in {time.time() - t0:.0f}s", flush=True)
    return tokenizer, model


def sync():
    # GPU work is asynchronous: wait for it before reading the clock
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cache_layers(cache):
    # transformers >= 4.56: cache.layers[i].keys ; older: cache.key_cache[i]
    if hasattr(cache, "layers"):
        return [layer.keys for layer in cache.layers]
    return list(cache.key_cache)
