"""Serving sweep: concurrency x tensor parallel x quantization over replayed traffic."""
from __future__ import annotations

import json
import math

from .backends import BackendUnavailable, prompt_ids
from .checks import item_max_new

# Illustrative on-demand $/GPU-hour and datasheet specs (dense bf16). Override with --prices FILE.
GPUS = {
    "H100-80GB": {"usd_per_hour": 2.99, "mem_gb": 80, "hbm_gbps": 3350, "bf16_tflops": 989, "fp8": True},
    "A100-80GB": {"usd_per_hour": 1.79, "mem_gb": 80, "hbm_gbps": 2039, "bf16_tflops": 312, "fp8": False},
    "L40S-48GB": {"usd_per_hour": 1.19, "mem_gb": 48, "hbm_gbps": 864, "bf16_tflops": 362, "fp8": True},
    "L4-24GB": {"usd_per_hour": 0.80, "mem_gb": 24, "hbm_gbps": 300, "bf16_tflops": 121, "fp8": True},
    "cpu": {"usd_per_hour": 0.10, "mem_gb": 16, "hbm_gbps": 50, "bf16_tflops": 1, "fp8": False},
}


def load_traffic(path):
    items = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item.get("prompt"), str) and not isinstance(item.get("messages"), list):
                raise ValueError(f"{path}:{n}: need a 'prompt' string or a 'messages' list")
            items.append(item)
    if not items:
        raise ValueError(f"{path}: no requests")
    return items


def pct(xs, p):
    """Nearest-rank percentile; None for empty input."""
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)] if xs else None


def cost_per_mtok(usd_per_gpu_hour, n_gpus, tokens_per_s):
    return usd_per_gpu_hour * n_gpus / (tokens_per_s * 3600) * 1e6 if tokens_per_s else None


def agreement(ref, cand):
    """(mean greedy-prefix agreement, exact-match rate) of token lists vs reference token lists."""
    pre = [next((i for i, (a, b) in enumerate(zip(r, c)) if a != b), min(len(r), len(c))) / max(len(r), len(c), 1)
           for r, c in zip(ref, cand)]
    return sum(pre) / len(pre), sum(r == c for r, c in zip(ref, cand)) / len(ref)


def _tokens(be, items, max_new):
    return [[s.token for s in be.greedy(prompt_ids(be, it), item_max_new(it, max_new), 1)] for it in items]


def run_sweep(make_backend, items, concurrencies, tps, quants, gpu, max_new):
    """make_backend(quant, tp, concurrency) -> Backend. Quality is greedy agreement against the
    same backend unquantized at tps[0]."""
    try:
        be = make_backend("none", tps[0], concurrencies[0])
        ref_tokens = _tokens(be, items, max_new)
        be.close()
    except BackendUnavailable:
        ref_tokens = None
    rows, quality = [], {}
    for quant in quants:
        for tp in tps:
            for conc in concurrencies:
                row = {"quant": quant, "tp": tp, "concurrency": conc}
                try:
                    be = make_backend(quant, tp, conc)
                except BackendUnavailable as e:
                    rows.append({**row, "status": f"skip: {e}"})
                    continue
                ids = [prompt_ids(be, it) for it in items]
                results, wall = [], 0.0
                for i in range(0, len(ids), conc):
                    # ponytail: one max_tokens per static batch (the batch max)
                    mt = max(item_max_new(it, max_new) for it in items[i:i + conc])
                    br = be.timed_batch(ids[i:i + conc], mt)
                    wall += br.wall
                    results += br.requests
                if ref_tokens is not None and (quant, tp) not in quality:
                    quality[(quant, tp)] = agreement(ref_tokens, _tokens(be, items, max_new))
                be.close()
                out_tok = sum(r.n_out for r in results)
                ttft = [r.ttft for r in results if r.ttft is not None]
                itl = [x for r in results for x in r.itl]
                thr = out_tok / wall if wall else 0.0
                agree, exact = quality.get((quant, tp), (None, None))
                rows.append({**row, "status": "ok", "simulated": be.simulated, "requests": len(results),
                             "out_tokens": out_tok, "ttft_p50_ms": _ms(pct(ttft, 50)),
                             "ttft_p95_ms": _ms(pct(ttft, 95)), "itl_p50_ms": _ms(pct(itl, 50)),
                             "itl_p95_ms": _ms(pct(itl, 95)), "tok_per_s": thr,
                             "usd_per_mtok": cost_per_mtok(gpu["usd_per_hour"], tp, thr),
                             "agreement": agree, "exact_match": exact,
                             "quality_delta": None if agree is None else 1 - agree})
    return rows


def _ms(s):
    return None if s is None else s * 1000


def recommend(rows, min_agreement):
    ok = [r for r in rows if r["status"] == "ok" and r["usd_per_mtok"] is not None
          and (r["agreement"] is None or r["agreement"] >= min_agreement)]
    return min(ok, key=lambda r: (r["usd_per_mtok"], r["ttft_p50_ms"] or 0), default=None)
