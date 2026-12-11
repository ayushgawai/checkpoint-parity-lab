"""Parity diff and targeted bring-up checks. Pure functions over the backend interface."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .backends import prompt_ids

PROBES = ["Hello world", " leading space", "line\nbreak", "tabs\tand  spaces", "naive cafe 42!"]
DEFAULT_CONVERSATION = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi there"}]


@dataclass
class Check:
    name: str
    status: str  # PASS | WARN | FAIL
    detail: str


def _check(name, fails, warns=(), ok="ok"):
    if fails:
        return Check(name, "FAIL", "; ".join([*fails, *warns]))
    return Check(name, "WARN", "; ".join(warns)) if warns else Check(name, "PASS", ok)


def _first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def check_tokenizer(ref, cand, probes=PROBES):
    fails, warns = [], []
    for attr in ("bos_id", "eos_id", "pad_id", "add_bos"):
        r, c = getattr(ref, attr), getattr(cand, attr)
        if r != c:
            fails.append(f"{attr}: ref={r} engine={c}")
    if set(ref.gen_eos_ids) != set(cand.gen_eos_ids):
        fails.append(f"stop ids: ref={sorted(ref.gen_eos_ids)} engine={sorted(cand.gen_eos_ids)} "
                     "(generation_config EOS not honoured?)")
    missing = {t: i for t, i in ref.added_tokens.items() if cand.added_tokens.get(t) != i}
    if missing:
        fails.append(f"added tokens missing/renumbered in engine: {sorted(missing)[:5]}")
    if ref.embed_size and ref.vocab_size > ref.embed_size:
        fails.append(f"tokenizer has {ref.vocab_size} ids but embedding has {ref.embed_size} rows")
    for text in [*probes, *(f"x{t}y" for t in ref.added_tokens)]:
        a, b = ref.encode(text), cand.encode(text)
        if a != b:
            i = _first_diff(a, b)
            fails.append(f"encode({text!r}) differs at {i}: ref={a[i:i + 4]} engine={b[i:i + 4]}")
            break
    if ref.pad_id is None:
        warns.append("no pad token (batched HF generate falls back to EOS)")
    return _check("tokenizer", fails, warns)


def check_chat_template(ref, cand, conversation=DEFAULT_CONVERSATION):
    if ref.chat_template is None:
        return Check("chat_template", "WARN", "checkpoint ships no chat_template; engine /chat endpoints "
                                              "will use a fallback or reject requests")
    fails, warns = [], []
    a, b = ref.render_chat(conversation), cand.render_chat(conversation)
    if b is None:
        fails.append("engine has no chat template")
    elif a != b:
        i = _first_diff(a, b)
        fails.append(f"rendered prompt differs at char {i}: ref={a[i:i + 24]!r} engine={b[i:i + 24]!r}")
    elif ref.encode(a, add_special_tokens=False) != cand.encode(b, add_special_tokens=False):
        fails.append("same rendered text tokenizes differently")
    for side, be, text in (("ref", ref, a), ("engine", cand, b)):
        if text and be.add_bos and be.bos_token and text.startswith(be.bos_token):
            warns.append(f"{side} template emits BOS and tokenizer adds BOS: re-tokenizing the rendered "
                         "prompt with add_special_tokens=True gives a double BOS")
    return _check("chat_template", fails, warns)


def check_ops(config, adapter, caps):
    """Static check of checkpoint/adapter features against what the engine implements."""
    if caps is None:
        return Check("ops", "PASS", "reference backend")
    fails, warns = [], []
    archs = config.get("architectures") or []
    if caps.get("archs") is not None and not set(archs) & caps["archs"]:
        fails.append(f"architecture {archs} not implemented by {caps['engine']}")
    if config.get("auto_map"):
        warns.append("checkpoint relies on trust_remote_code modeling; engine uses its own implementation")
    rope = config.get("rope_scaling") or {}
    rtype = rope.get("rope_type") or rope.get("type")
    if rtype and rtype not in caps["rope_types"]:
        fails.append(f"rope_scaling type {rtype!r} not supported")
    qm = (config.get("quantization_config") or {}).get("quant_method")
    if qm and caps.get("quant_methods") is not None and qm not in caps["quant_methods"]:
        fails.append(f"quantization method {qm!r} not supported")
    if adapter:
        targets = adapter.get("target_modules") or []
        if isinstance(targets, str):
            if targets != "all-linear":
                warns.append(f"target_modules is a regex ({targets!r}); cannot verify statically")
        else:
            bad = sorted(set(targets) - caps["lora_modules"])
            if bad:
                fails.append(f"LoRA targets not supported by engine: {bad}")
        if (adapter.get("r") or 0) > caps["max_lora_rank"]:
            fails.append(f"LoRA rank {adapter['r']} > engine max {caps['max_lora_rank']}")
        if adapter.get("use_dora") and not caps["dora"]:
            fails.append("DoRA adapters not supported")
        if adapter.get("modules_to_save") and not caps["modules_to_save"]:
            fails.append(f"modules_to_save {adapter['modules_to_save']} would be silently dropped")
    return _check("ops", fails, warns)


@dataclass
class Diff:
    exact: bool
    first_div: int | None
    near_tie: bool  # divergence where ref's margin over the engine's pick was < tol
    topk_overlap: float
    max_lp_diff: float
    ref_len: int
    cand_len: int


def diff_greedy(ref, cand, tol):
    """Compare greedy Steps. Logprobs are compared only up to the first divergence: after it the
    contexts differ and logits are no longer comparable."""
    n = min(len(ref), len(cand))
    first = next((i for i in range(n) if ref[i].token != cand[i].token), None)
    if first is None and len(ref) != len(cand):
        first = n  # one side stopped early: stop-token mismatch
    upto = n if first is None else min(first + 1, n)
    overlaps, diffs = [], [0.0]
    for r, c in zip(ref[:upto], cand[:upto]):
        rd, cd = dict(r.topk), dict(c.topk)
        shared = rd.keys() & cd.keys()
        overlaps.append(len(shared) / max(len(rd), 1))
        diffs += [abs(rd[t] - cd[t]) for t in shared]
    near_tie = False
    if first is not None and first < n:
        rd = dict(ref[first].topk)
        pick = cand[first].token
        near_tie = pick in rd and rd[ref[first].token] - rd[pick] < tol
    return Diff(first is None, first, near_tie, sum(overlaps) / max(len(overlaps), 1), max(diffs), len(ref), len(cand))


def item_max_new(item, max_new):
    return min(item.get("max_tokens", max_new), max_new)


def reference_outputs(ref, items, max_new, k):
    return [ref.greedy(prompt_ids(ref, it), item_max_new(it, max_new), k) for it in items]


def run_parity(ref, cand, items, ref_out, max_new, k, tol):
    convs = next((it["messages"] for it in items if "messages" in it), DEFAULT_CONVERSATION)
    checks = [check_chat_template(ref, cand, convs), check_tokenizer(ref, cand),
              check_ops(ref.config(), ref.adapter_config(), cand.capabilities())]
    diffs = [diff_greedy(r, cand.greedy(prompt_ids(cand, it), item_max_new(it, max_new), k), tol)
             for it, r in zip(items, ref_out)]
    exact = sum(d.exact for d in diffs)
    ties = sum(d.near_tie for d in diffs)
    worst = max(d.max_lp_diff for d in diffs)
    bad = len(diffs) - exact - ties
    checks.append(Check("greedy", "FAIL" if bad or worst > tol else "PASS",
                        f"{exact}/{len(diffs)} exact, {ties} near-tie, {bad} real divergence, "
                        f"max |dlogprob| {worst:.4f} (tol {tol})"))
    status = "FAIL" if any(c.status == "FAIL" for c in checks) else "PASS"
    return {"engine": cand.name, "status": status, "checks": [asdict(c) for c in checks],
            "prompts": [asdict(d) for d in diffs],
            "summary": {"exact": exact, "near_tie": ties, "n": len(diffs), "max_lp_diff": worst,
                        "topk_overlap": sum(d.topk_overlap for d in diffs) / len(diffs)}}
