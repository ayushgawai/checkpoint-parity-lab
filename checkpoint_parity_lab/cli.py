"""cpl: checkpoint bring-up parity + serving sweep.

  cpl parity  diff engines against the reference, run bring-up checks, emit a pytest
  cpl sweep   concurrency x tp x quant sweep on replayed traffic
  cpl all     both, one report
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .backends import BackendUnavailable, load_backend
from .checks import reference_outputs, run_parity
from .report import emit_pytest, markdown, slug
from .sweep import GPUS, load_traffic, recommend, run_sweep


def _csv(s, cast=str):
    return [cast(x) for x in s.split(",") if x]


def main(argv=None):
    p = argparse.ArgumentParser(prog="cpl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["parity", "sweep", "all"])
    p.add_argument("--model", default="sshleifer/tiny-gpt2", help="HF id or local path ('toy' for the toy backend)")
    p.add_argument("--adapter", help="LoRA adapter path or HF id")
    p.add_argument("--reference", default="hf", help="reference backend: hf | toy")
    p.add_argument("--engines", default="vllm,sglang", help="comma list: vllm,sglang,hf,toy[:flag+flag]")
    p.add_argument("--backend", help="sweep backend (default: --reference)")
    p.add_argument("--traffic", default="examples/traffic.jsonl", help="JSONL with prompt|messages[, max_tokens]")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--tol", type=float, default=0.1, help="max abs logprob diff / near-tie margin")
    p.add_argument("--concurrency", default="1,4,8")
    p.add_argument("--tp", default="1")
    p.add_argument("--quant", default="none,fp8,awq,int8")
    p.add_argument("--gpu", help="price-table row (default: cpu for hf, H100-80GB otherwise)")
    p.add_argument("--prices", help="JSON price table, same schema as sweep.GPUS")
    p.add_argument("--quant-checkpoint", action="append", default=[], metavar="QUANT=PATH",
                   help="pre-quantized checkpoint for vllm/sglang, e.g. awq=org/model-AWQ")
    p.add_argument("--sim-params", type=float, default=8e9, help="parameter count the toy timing model simulates")
    p.add_argument("--min-agreement", type=float, default=0.9)
    p.add_argument("--out-dir", default="out")
    p.add_argument("--no-emit-test", action="store_true")
    a = p.parse_args(argv)

    items = load_traffic(a.traffic)
    gpus = GPUS
    if a.prices:
        with open(a.prices) as f:
            gpus = json.load(f)
    backend = a.backend or a.reference
    gpu = a.gpu or ("cpu" if backend == "hf" else "H100-80GB")
    if gpu not in gpus:
        p.error(f"--gpu {gpu!r} not in price table {sorted(gpus)}")
    meta = {"model": a.model, "adapter": a.adapter, "reference": a.reference, "backend": backend, "gpu": gpu,
            "n_prompts": len(items), "max_new": a.max_new, "topk": a.topk, "tol": a.tol,
            "min_agreement": a.min_agreement}
    out_dir = os.path.join(a.out_dir, slug(a.model))
    os.makedirs(out_dir, exist_ok=True)
    parity = sweep = rec = None

    if a.command in ("parity", "all"):
        try:
            ref = load_backend(a.reference, a.model, a.adapter)
        except BackendUnavailable as e:
            print(f"reference backend {a.reference!r} unavailable: {e}", file=sys.stderr)
            return 2
        ref_out = reference_outputs(ref, items, a.max_new, a.topk)
        parity = []
        for spec in _csv(a.engines):
            try:
                cand = load_backend(spec, a.model, a.adapter)
            except BackendUnavailable as e:
                parity.append({"engine": spec, "status": "SKIP", "reason": str(e)})
                continue
            parity.append(run_parity(ref, cand, items, ref_out, a.max_new, a.topk, a.tol))
            cand.close()
        if not a.no_emit_test:
            path = emit_pytest(os.path.join(out_dir, f"test_compat_{slug(a.model)}.py"), meta, ref, items[:3], parity)
            print(f"wrote {path}", file=sys.stderr)

    if a.command in ("sweep", "all"):
        qc = dict(kv.split("=", 1) for kv in a.quant_checkpoint)

        def make(quant, tp, conc):
            return load_backend(backend, a.model, a.adapter, quant=quant, tp=tp, concurrency=conc, gpu=gpus[gpu],
                                quant_checkpoints=qc, sim_params=a.sim_params)

        sweep = run_sweep(make, items, _csv(a.concurrency, int), _csv(a.tp, int), _csv(a.quant), gpus[gpu], a.max_new)
        rec = recommend(sweep, a.min_agreement)

    md = markdown(meta, parity, sweep, rec)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"meta": meta, "parity": parity, "sweep": sweep, "recommendation": rec}, f, indent=1)
    print(md)
    return 1 if parity and any(r["status"] == "FAIL" for r in parity) else 0


if __name__ == "__main__":
    sys.exit(main())
