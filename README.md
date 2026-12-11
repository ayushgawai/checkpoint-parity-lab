# checkpoint-parity-lab

Bring up a custom LLM checkpoint (plus an optional LoRA adapter) in **vLLM** and **SGLang**, diff greedy
tokens and top-k logprobs against a **Hugging Face Transformers** reference, and catch the usual bring-up
bugs before they reach production. Then sweep concurrency x tensor parallel x quantization on replayed
traffic and report TTFT, ITL, throughput, $/Mtok and quality delta. For each checkpoint it writes a
pytest compatibility file and a short markdown report.

The core (checks, diff, sweep, report, test emitter, toy backend) uses only the standard library. Each
engine sits behind an optional extra and is **skipped cleanly** when it isn't installed or there's no GPU.

## What it catches

| Bring-up bug | Check | How it shows up |
|---|---|---|
| Engine renders a different chat template (fallback template, stale template, adapter template ignored) | `chat_template` | First differing char of the rendered prompt, side by side |
| Template emits BOS **and** tokenizer adds BOS | `chat_template` (WARN) | "double BOS" warning for whichever side does it |
| BOS/EOS/PAD id or add-BOS behaviour differs | `tokenizer` | `add_bos: ref=True engine=False`, probe-string id diff |
| Engine stops only on tokenizer EOS, ignores `generation_config` EOS list | `tokenizer` | `stop ids: ref=[2, 5] engine=[2]`, length-mismatch divergence |
| Added tokens unknown or renumbered in the engine tokenizer | `tokenizer` | Missing token list plus `encode('x<|end|>y')` diff |
| Tokenizer emits ids with no embedding row | `tokenizer` | `tokenizer has N ids but embedding has M rows` |
| Architecture / rope-scaling type / quant method the engine doesn't implement | `ops` | e.g. `rope_scaling type 'yarn' not supported` |
| LoRA targets, rank, DoRA or `modules_to_save` the engine can't serve | `ops` | e.g. `LoRA targets not supported by engine: ['embed_tokens']` |
| Silent numerics drift | `greedy` | Exact / near-tie / real divergence counts, max abs logprob diff |

The greedy diff is **tie-aware**. When the engine's pick differs from the reference at a step where the
reference's margin over that pick is below `--tol`, it counts as a near-tie, which is normal for
bf16 vs fp32. Logprobs are compared only up to the first divergence, because after that point the two
contexts differ and the comparison means nothing.

## Design

```
                 traffic.jsonl (prompt | messages, max_tokens)
                              |
                              v
  +-------------------+   prompt_ids(be, item)   +-------------------------------+
  | reference backend |<------------------------>| candidate engines             |
  |  hf (Transformers)|   each side renders its  |  vllm | sglang | hf | toy:*   |
  |  or toy           |   OWN chat template      |  (BackendUnavailable -> SKIP) |
  +---------+---------+                          +---------------+---------------+
            |  tokenizer view, config, greedy(top-k)             |
            +----------------------+-----------------------------+
                                   v
                 checks.py: chat_template | tokenizer | ops | greedy diff
                                   |
            +----------------------+------------------------+
            v                                               v
   report.emit_pytest()                          sweep.run_sweep()
   out/<model>/test_compat_<model>.py            quant x tp x concurrency
   (golden ids/tokens + engine parity)           timed_batch() -> TTFT/ITL/tok/s
                                                 price table -> $/Mtok
                                                 greedy agreement vs unquantized
                                   |
                                   v
                     out/<model>/report.md + results.json
```

| Component | File | Choice | Why |
|---|---|---|---|
| Backend interface | `backends.py` | One small class: tokenizer view, `greedy(ids, n, k)`, `timed_batch(batch, n)` | Every check and the sweep run unchanged against any engine |
| Transformers reference | `backends.py:HFBackend` | `generate(output_logits=True)`; a no-op `LogitsProcessor` timestamps each decode step | Real TTFT/ITL on CPU without hand-rolling a KV-cache loop |
| CPU quantization | `backends.py:fake_quantize` | Weight-only round trip: int8 per-row, fp8 e4m3 per-tensor, int4 g128 RTN as the "awq" stand-in | Measures the accuracy effect on CPU. Gives no speed-up, and the report says so |
| vLLM / SGLang | `backends.py` | Offline engines with `prompt_token_ids` input; fp8 is online, awq/int8 come from `--quant-checkpoint` | Matches how those engines actually quantize |
| Toy backend | `backends.py:ToyBackend` | Logits are a seeded hash of the full context; flags inject each bug; roofline timing | Pure-stdlib way to test the checkers themselves, plus a labelled simulator |
| Engine-owned prompt building | `prompt_ids` | Chat items are rendered by *each* engine and encoded with `add_special_tokens=False` | Template bugs show up end to end, not just in a string compare |
| Greedy diff | `checks.py:diff_greedy` | Compare up to the first divergence; near-tie classification | Avoids false alarms from bf16 tie flips |
| Ops check | `checks.py:check_ops` | Static comparison of config/adapter against engine capabilities (live registry when installed) | Catches unsupported features before a long load or a silent wrong answer |
| Sweep | `sweep.py` | Static batches of size `concurrency`, nearest-rank p50/p95, `$/h x tp / (tok/s x 3600) x 1e6` | Simple and reproducible, with numbers you can audit by hand |
| Quality delta | `sweep.py:agreement` | Greedy-prefix agreement and exact-match rate vs the same backend unquantized | Isolates the quantization effect from engine effects |
| Compat test | `report.py:emit_pytest` | Golden special ids, template hash, prompt ids, greedy tokens; one test per engine | Engines that failed are recorded as known-incompatible and skipped; engines that weren't available run when they become available |

## Install

```bash
pip install -e ".[dev]"                 # core + pytest (stdlib only, toy backend)
pip install -e ".[hf,dev]"              # + torch/transformers/peft for the real CPU reference
pip install -e ".[vllm]"                # GPU box
pip install -e ".[sglang]"              # GPU box
```

## Run

```bash
# CPU, real Transformers reference with a tiny model (vllm/sglang skip on CPU)
cpl all --model sshleifer/tiny-gpt2 --engines hf,vllm,sglang --concurrency 1,4 --max-new 8

# Chat-template-bearing tiny model, with a LoRA adapter
cpl parity --model HuggingFaceTB/SmolLM2-135M-Instruct --adapter path/to/lora --engines hf,vllm,sglang

# GPU box: real engines, real sweep, AWQ from a pre-quantized checkpoint
cpl all --model my-org/my-ckpt --engines vllm,sglang --backend vllm --gpu H100-80GB \
        --tp 1,2 --concurrency 8,32,64 --quant none,fp8,awq --quant-checkpoint awq=my-org/my-ckpt-AWQ

# Toy simulation (no dependencies): bug-injection matrix + roofline sweep
python -m checkpoint_parity_lab all --model toy --reference toy \
       --engines toy,toy:no-bos,toy:chat-template,toy:eos --gpu L4-24GB --tp 1,2
```

Outputs go to `out/<model>/report.md`, `results.json` and `test_compat_<model>.py`. The command exits
`1` when any engine fails parity and `2` when the reference can't load, so it works as a CI gate.

Traffic is JSONL with either `{"prompt": "...", "max_tokens": 16}` or
`{"messages": [{"role": "user", "content": "..."}], "max_tokens": 16}` (see `examples/traffic.jsonl`).
The price table (`sweep.GPUS`) holds illustrative on-demand prices and datasheet specs. Override it
with `--prices prices.json` using the same schema.

## Test

```bash
pytest -q                              # CI: toy + checks + sweep; HF tests run when the [hf] extra is installed
python -m unittest discover -s tests   # same suite, no pytest needed
pytest out/toy/test_compat_toy.py      # an emitted per-checkpoint compatibility test
```

## Sanity runs

These were captured in the build environment: macOS, Python 3.15, **no torch, no GPU, and no
permission to install packages**. So only the stdlib toy path ran here. The Transformers CPU path is
covered by `tests/test_e2e.py::TransformersCPU` and the `hf,dev` CI job, but **it has not been
executed in this environment**.

**Test suite** (`python3 -m unittest discover -s tests`):

```
Ran 32 tests in 0.112s
OK (skipped=2)        # the 2 skips are the Transformers CPU tests (torch not installed here)
```

**Bug-injection matrix.** The toy reference against toy engines with one injected bug each. Every bug
fails the check that targets it, and the `numerics` engine (tiny kernel noise) still passes:

```
$ python3 -m checkpoint_parity_lab parity --model toy --reference toy --max-new 24 \
    --engines toy,toy:numerics,toy:no-bos,toy:double-bos,toy:chat-template,toy:eos,toy:added-tokens,toy:unsupported-op,vllm,sglang,hf

| engine | status | exact | near-tie | max abs dlogprob | top-k overlap | chat_template | tokenizer | ops |
|---|---|---|---|---|---|---|---|---|
| toy | PASS | 12/12 | 0 | 0.0000 | 1.00 | PASS | PASS | PASS |
| toy:numerics | PASS | 12/12 | 0 | 0.0179 | 1.00 | PASS | PASS | PASS |
| toy:no-bos | FAIL | 6/12 | 0 | 2.1755 | 0.52 | PASS | FAIL | PASS |
| toy:double-bos | FAIL | 6/12 | 0 | 3.2300 | 0.55 | FAIL | PASS | PASS |
| toy:chat-template | FAIL | 6/12 | 0 | 0.6951 | 0.52 | FAIL | PASS | PASS |
| toy:eos | FAIL | 4/12 | 0 | 0.0000 | 1.00 | PASS | FAIL | PASS |
| toy:added-tokens | FAIL | 6/12 | 0 | 1.8255 | 0.53 | FAIL | FAIL | PASS |
| toy:unsupported-op | FAIL | 3/12 | 1 | 1.6752 | 0.88 | PASS | PASS | FAIL |
| vllm | SKIP | | | | | | | |
| sglang | SKIP | | | | | | | |
| hf | SKIP | | | | | | | |

- toy:no-bos / tokenizer FAIL: add_bos: ref=True engine=False; encode('Hello world') differs at 0: ref=[1, 46, 75, 82] engine=[46, 75, 82, 82]
- toy:chat-template / chat_template FAIL: rendered prompt differs at char 10: ref='You are concise.<|end|>\n' engine='\nYou are concise.\n<|user'
- toy:eos / tokenizer FAIL: stop ids: ref=[2, 5] engine=[2] (generation_config EOS not honoured?)
- toy:added-tokens / tokenizer FAIL: added tokens missing/renumbered in engine: ['<|end|>']; encode('x<|end|>y') differs at 2: ref=[5, 95] engine=[34, 98, 75, 84]
- toy:unsupported-op / ops FAIL: rope_scaling type 'yarn' not supported
- vllm skipped: vllm not installed (pip install '.[vllm]')
- hf skipped: transformers not installed (pip install '.[hf]')
```

Only 6 of the 12 prompts diverge for the template and BOS bugs, which is expected. The 6 raw-prompt
items don't go through the chat template, and the chat items are encoded with
`add_special_tokens=False`. The eos bug changes no logprob, only where generation stops.

**Serving sweep (simulated).** This is an analytic roofline for an 8B-parameter model on the
`L4-24GB` price row. Timing comes from the formula, **not from measurement**. The quality columns
come from seeded logit noise, so they show how the plumbing works but are **not a prediction** of real
fp8/awq/int8 quality (int8 beating fp8 here is a noise draw). The run takes about 0.15 s.

```
$ python3 -m checkpoint_parity_lab sweep --model toy --reference toy --gpu L4-24GB --concurrency 1,8 --tp 1,2 --max-new 24

| quant | tp | conc | TTFT p50 ms | TTFT p95 ms | ITL p50 ms | tok/s | $/Mtok | agreement | exact | status |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 1 | 1 | 76.2 | 76.2 | 76.21 | 13.1 | 16.935 | 1.00 | 1.00 | ok |
| none | 1 | 8 | 76.2 | 76.2 | 76.35 | 46.1 | 4.824 | 1.00 | 1.00 | ok |
| none | 2 | 1 | 39.1 | 39.1 | 39.08 | 25.6 | 17.366 | 1.00 | 1.00 | ok |
| none | 2 | 8 | 39.1 | 39.1 | 39.22 | 89.7 | 4.952 | 1.00 | 1.00 | ok |
| fp8 | 1 | 1 | 38.1 | 38.1 | 38.12 | 26.2 | 8.470 | 0.92 | 0.92 | ok |
| fp8 | 1 | 8 | 38.1 | 38.1 | 38.26 | 103.1 | 2.155 | 0.92 | 0.92 | ok |
| fp8 | 2 | 1 | 20.0 | 20.0 | 20.03 | 49.9 | 8.900 | 0.92 | 0.92 | ok |
| fp8 | 2 | 8 | 20.0 | 20.0 | 20.17 | 195.9 | 2.269 | 0.92 | 0.92 | ok |
| awq | 1 | 1 | 21.4 | 21.4 | 21.45 | 46.6 | 4.766 | 0.66 | 0.58 | ok |
| awq | 1 | 8 | 74.8 | 74.8 | 21.59 | 164.2 | 1.354 | 0.66 | 0.58 | ok |
| awq | 2 | 1 | 11.7 | 11.7 | 11.69 | 85.5 | 5.197 | 0.66 | 0.58 | ok |
| awq | 2 | 8 | 38.4 | 38.4 | 11.83 | 301.8 | 1.473 | 0.66 | 0.58 | ok |
| int8 | 1 | 1 | 38.1 | 38.1 | 38.12 | 26.2 | 8.470 | 1.00 | 1.00 | ok |
| int8 | 1 | 8 | 38.1 | 38.1 | 38.26 | 96.0 | 2.315 | 1.00 | 1.00 | ok |
| int8 | 2 | 1 | 20.0 | 20.0 | 20.03 | 49.9 | 8.900 | 1.00 | 1.00 | ok |
| int8 | 2 | 8 | 20.0 | 20.0 | 20.17 | 182.3 | 2.438 | 1.00 | 1.00 | ok |

**Cheapest config with agreement >= 0.9:** fp8, tp=1, concurrency=8 at $2.155/Mtok, TTFT p50 38.1 ms.
```

The shape is what a bandwidth-bound decode model predicts. ITL is weight-bytes / HBM-bandwidth, so
quantization and TP cut it. Batching raises throughput almost for free until compute takes over,
which is why AWQ's TTFT at concurrency 8 rises: 4-bit weights don't speed up the bf16 prefill matmuls.

**Emitted compatibility test** (`out/toy/test_compat_toy.py`, run directly):

```
PASS test_special_tokens_unchanged
PASS test_chat_template_unchanged
PASS test_reference_prompt_ids_and_greedy_tokens
PASS test_engine_toy
PASS test_engine_toy_numerics
SKIP test_engine_toy_no_bos - known incompatible: tokenizer: add_bos: ref=True engine=False; ...
SKIP test_engine_vllm - vllm unavailable: vllm not installed (pip install '.[vllm]')
```

## Limitations

- **Unverified engine code.** The vLLM and SGLang backends follow those engines' documented offline
  APIs (`LLM.generate` with `prompt_token_ids` and `logprobs`; `sgl.Engine.generate` with
  `return_logprob`), but they have **never run**. No GPU was available, and those APIs change between
  releases. Expect small fixes on first contact.
- **Transformers path not executed here.** It is written against stable `generate` APIs and covered by
  tests that skip without torch. I could not run those tests in the build environment, so the first CI
  run with the `hf` extra is the real check.
- **CPU quantization is fake-quant.** It is weight-only round-trip, so it measures accuracy impact but
  gives no speed-up. "awq" on the Transformers backend is plain int4 g128 round-to-nearest, with no
  activation-aware scaling. Real AWQ and INT8 (W8A8) on vLLM/SGLang need a pre-quantized checkpoint
  (`--quant-checkpoint`).
- **Tensor parallel** runs only on vLLM/SGLang (real) or the toy model (simulated). The Transformers
  backend skips tp>1.
- **The sweep uses static batches**, with one `max_tokens` per batch (the batch max). It doesn't model
  continuous batching or arrival times from the traffic file. vLLM's V1 engine may not expose
  per-request TTFT, and SGLang offline doesn't, so those cells show `n/a`, while throughput and cost
  are still measured.
- **The toy roofline** ignores KV-cache bandwidth and memory, attention FLOPs, and interconnect
  topology. Use it to sanity-check the pipeline, not to plan capacity.
- **The ops check is static.** Rope types, LoRA-able module names and DoRA support are hand-maintained
  tables. Architecture and quant-method lists are read live from vLLM when it's installed. It can't
  detect a kernel that is present but numerically wrong. The greedy diff covers that case.
- **Greedy-prefix agreement** is a strict, cheap quality proxy. It isn't a task metric: a single early
  flip zeroes the rest of that prompt.
- **Prices** in `sweep.GPUS` are illustrative. Pass your own with `--prices`.

## License

MIT, see [LICENSE](LICENSE).
