"""Estimate one sequence's dense weights and KV cache in bytes."""
import json
import math
import sys


def estimate(*, parameters, weight_bits, layers, kv_heads, head_dim, context, cache_bits,
             overhead_bytes, ram_bytes, vram_bytes=0, unified=False):
    for value in (parameters, layers, kv_heads, head_dim, context, cache_bits, ram_bytes):
        if type(value) is not int or value <= 0:
            raise ValueError("Supply positive model dimensions, precision and RAM.")
    if type(weight_bits) not in (int, float) or not math.isfinite(weight_bits) or weight_bits <= 0:
        raise ValueError("Supply a positive effective bits-per-weight value.")
    if type(unified) is not bool or any(type(v) is not int or v < 0 for v in (overhead_bytes, vram_bytes)):
        raise ValueError("Invalid memory inputs.")
    weights = math.ceil(parameters * weight_bits / 8)
    cache = (2 * layers * kv_heads * head_dim * context * cache_bits + 7) // 8
    required = weights + cache + overhead_bytes
    return dict(weights=weights, kv_cache=cache, required=required, fits_ram=required <= ram_bytes,
                fits_gpu=required <= (ram_bytes if unified else vram_bytes))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Pass a JSON object of model dimensions and memory budgets as one argument.")
    else:
        print(json.dumps(estimate(**json.loads(sys.argv[1]))))
