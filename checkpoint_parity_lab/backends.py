"""Engine backends behind one small interface.

Every backend exposes a tokenizer view (special ids, added tokens, chat rendering),
greedy decoding with top-k logprobs, and timed batched generation for the sweep.

  toy     pure-stdlib deterministic "checkpoint" with injectable bring-up bugs; simulated timing
  hf      Hugging Face Transformers reference (CPU ok); quant = weight-only fake-quant
  vllm    vLLM offline engine (extra + CUDA GPU)
  sglang  SGLang offline engine (extra + CUDA GPU)
"""
from __future__ import annotations

import importlib.util
import math
import random
import time
from dataclasses import dataclass

QUANTS = ("none", "fp8", "awq", "int8")
ROPE_TYPES = {"default", "linear", "dynamic", "yarn", "longrope", "llama3", "su", "mrope"}
# ponytail: static list of LoRA-able projection names; ask the engine's model class for exactness.
LORA_LINEAR = {
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "down_proj",
    "gate_up_proj", "c_attn", "c_proj", "c_fc", "query_key_value", "dense", "dense_h_to_4h",
    "dense_4h_to_h", "fc1", "fc2", "out_proj",
}


class BackendUnavailable(RuntimeError):
    """Engine can't run here: extra not installed, no GPU, or config unsupported."""


@dataclass
class Step:
    token: int
    topk: list  # [(token_id, logprob)], best first


@dataclass
class Timing:
    ttft: float | None  # seconds; None when the engine doesn't expose it
    itl: list  # seconds between consecutive output tokens
    n_out: int


@dataclass
class BatchResult:
    wall: float
    requests: list  # [Timing]


class Backend:
    name = "base"
    simulated = False
    bos_id = eos_id = pad_id = None
    bos_token = None
    add_bos = False
    gen_eos_ids: tuple = ()
    added_tokens: dict = {}
    vocab_size = embed_size = 0
    chat_template = None

    def encode(self, text, add_special_tokens=True):
        raise NotImplementedError

    def render_chat(self, messages):
        """Rendered chat prompt string, or None when the checkpoint ships no template."""
        raise NotImplementedError

    def config(self):
        return {}

    def adapter_config(self):
        return None

    def capabilities(self):
        return None  # None = reference: supports whatever it managed to load

    def greedy(self, ids, max_new, k):
        raise NotImplementedError

    def timed_batch(self, batch, max_new):
        raise NotImplementedError

    def close(self):
        pass


def prompt_ids(be, item):
    """Token ids exactly as this engine would build them for one traffic item."""
    if "messages" in item:
        text = be.render_chat(item["messages"])
        if text is not None:
            return be.encode(text, add_special_tokens=False)  # template carries its own BOS
        text = "".join(f"{m['role']}: {m['content']}\n" for m in item["messages"]) + "assistant:"
        return be.encode(text)
    return be.encode(item["prompt"])


def _log_softmax(z):
    m = max(z)
    s = m + math.log(sum(math.exp(x - m) for x in z))
    return [x - s for x in z]


# --------------------------------------------------------------------------- toy

TOY_SPECIALS = ["<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>"]
TOY_VOCAB = TOY_SPECIALS + [chr(c) for c in range(32, 127)] + ["\n"]
TOY_ID = {t: i for i, t in enumerate(TOY_VOCAB)}
TOY_CONFIG = {
    "architectures": ["ToyForCausalLM"],
    "model_type": "toy",
    "vocab_size": len(TOY_VOCAB),
    "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
}


class ToyBackend(Backend):
    """Deterministic stand-in checkpoint. Logits are a seeded function of the whole context,
    so any prompt difference (template, BOS, tokenization) changes the output, like a real LM.

    flags inject classic bring-up bugs on the candidate side:
      no-bos          tokenizer stops prepending BOS
      double-bos      chat template also emits BOS text
      chat-template   engine falls back to a different chat template
      eos             engine ignores generation_config EOS (stops only on tokenizer EOS)
      added-tokens    engine tokenizer doesn't know the added token <|end|>
      unsupported-op  engine lacks yarn rope scaling and silently computes wrong logits
      numerics        tiny kernel-level noise (bf16 vs fp32 style); should still pass
    """

    FLAGS = {"no-bos", "double-bos", "chat-template", "eos", "added-tokens", "unsupported-op", "numerics"}
    NOISE = {"none": 0.0, "fp8": 0.01, "int8": 0.015, "awq": 0.08}  # logit noise sd per quant
    BYTES = {"none": 2.0, "fp8": 1.0, "int8": 1.0, "awq": 0.5625}  # bytes/param incl. scales
    FLOP_MULT = {"none": 1.0, "fp8": 2.0, "int8": 2.0, "awq": 1.0}  # tensor-core speedup vs bf16
    simulated = True

    def __init__(self, flags=(), quant="none", tp=1, gpu=None, sim_params=8e9, seed=0):
        flags = {f for f in flags if f}
        if flags - self.FLAGS:
            raise ValueError(f"unknown toy flags {sorted(flags - self.FLAGS)}; choose from {sorted(self.FLAGS)}")
        self.flags, self.quant, self.tp, self.gpu, self.P, self.seed = flags, quant, tp, gpu, sim_params, seed
        self.name = "toy" + (":" + "+".join(sorted(flags)) if flags else "")
        if gpu is not None:
            if quant == "fp8" and not gpu.get("fp8"):
                raise BackendUnavailable("GPU has no FP8 tensor cores")
            need = self.P * self.BYTES[quant] / tp / 1e9
            if need > 0.9 * gpu["mem_gb"]:  # ponytail: weights only, KV cache not budgeted
                raise BackendUnavailable(f"OOM: {need:.0f} GB weights/GPU > 90% of {gpu['mem_gb']} GB")
        self.bos_id, self.eos_id, self.pad_id = TOY_ID["<s>"], TOY_ID["</s>"], TOY_ID["<pad>"]
        self.bos_token = "<s>"
        self.add_bos = "no-bos" not in flags
        self.gen_eos_ids = (self.eos_id,) if "eos" in flags else (self.eos_id, TOY_ID["<|end|>"])
        self._specials = [t for t in TOY_SPECIALS if not ("added-tokens" in flags and t == "<|end|>")]
        self.added_tokens = {t: TOY_ID[t] for t in self._specials[3:]}
        self.vocab_size = self.embed_size = len(TOY_VOCAB)
        self.chat_template = ("<s>" if "double-bos" in flags else "") + (
            "toy-fallback" if "chat-template" in flags else "toy-chat-v1")

    def encode(self, text, add_special_tokens=True):
        ids = [self.bos_id] if add_special_tokens and self.add_bos else []
        i = 0
        while i < len(text):
            for tok in self._specials:
                if text.startswith(tok, i):
                    ids.append(TOY_ID[tok])
                    i += len(tok)
                    break
            else:
                ids.append(TOY_ID.get(text[i], TOY_ID["?"]))
                i += 1
        return ids

    def render_chat(self, messages):
        bos = "<s>" if "double-bos" in self.flags else ""
        if "chat-template" in self.flags:
            body = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)
        else:
            body = "".join(f"<|{m['role']}|>{m['content']}<|end|>\n" for m in messages)
        return bos + body + "<|assistant|>"

    def config(self):
        return dict(TOY_CONFIG)

    def capabilities(self):
        rope = ROPE_TYPES - ({"yarn"} if "unsupported-op" in self.flags else set())
        return {"engine": "toy", "archs": {"ToyForCausalLM"}, "rope_types": rope, "lora_modules": LORA_LINEAR,
                "max_lora_rank": 64, "dora": False, "modules_to_save": False,
                "quant_methods": {"fp8", "awq", "compressed-tensors"}}

    @staticmethod
    def _roll(h, tok):
        return (h * 1_000_003 + tok + 1) % (2**61 - 1)

    def _logits(self, h, n_gen):
        rng = random.Random(h)
        z = [rng.gauss(0.0, 3.0) for _ in TOY_VOCAB]
        z[self.pad_id] = z[self.bos_id] = -1e9
        z[TOY_ID["<|end|>"]] += 0.3 * n_gen  # end-of-turn grows likelier, giving varied lengths
        sd = self.NOISE[self.quant] + 0.005 * ("numerics" in self.flags) + 0.5 * ("unsupported-op" in self.flags)
        if sd:
            r2 = random.Random(h * 31 + QUANTS.index(self.quant) + 7)
            z = [x + r2.gauss(0.0, sd) for x in z]
        return z

    def greedy(self, ids, max_new, k):
        h = 1469598103 + self.seed
        for t in ids:
            h = self._roll(h, t)
        steps = []
        for n in range(max_new):
            lp = _log_softmax(self._logits(h, n))
            top = sorted(range(len(lp)), key=lp.__getitem__, reverse=True)[:k]
            steps.append(Step(top[0], [(t, lp[t]) for t in top]))
            if top[0] in self.gen_eos_ids:
                break
            h = self._roll(h, top[0])
        return steps

    def timed_batch(self, batch, max_new):
        """Analytic roofline timing for a static batch on self.gpu (simulated, not measured)."""
        if self.gpu is None:
            raise BackendUnavailable("toy timing needs a GPU spec")
        outs = [len(self.greedy(ids, max_new, 1)) for ids in batch]
        g, q, tp = self.gpu, self.quant, self.tp
        bw = g["hbm_gbps"] * 1e9 * 0.7
        flops = g["bf16_tflops"] * 1e12 * 0.5 * self.FLOP_MULT[q]
        weights = self.P * self.BYTES[q] / tp / bw
        comm = 64 * 15e-6 * (tp > 1)  # ponytail: flat all-reduce cost per step, no topology model
        prefill = max(2 * self.P * sum(map(len, batch)) / (tp * flops), weights) + comm
        step = max(weights, 2 * self.P * len(batch) / (tp * flops)) + comm + 2e-5 * len(batch)
        reqs = [Timing(prefill, [step] * (n - 1), n) for n in outs]
        return BatchResult(prefill + step * (max(outs) - 1), reqs)


# --------------------------------------------------------------------------- hf

def _has(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _hf_view(be, tok, model_config, gen_eos):
    """Fill the tokenizer view from a Hugging Face tokenizer (shared by hf / vllm / sglang)."""
    be.tok = tok
    be.bos_id, be.eos_id, be.pad_id, be.bos_token = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, tok.bos_token
    probe = tok.encode("a", add_special_tokens=True)
    be.add_bos = tok.bos_token_id is not None and probe[:1] == [tok.bos_token_id]
    gen_eos = gen_eos if isinstance(gen_eos, (list, tuple)) else [gen_eos]
    be.gen_eos_ids = tuple(sorted({i for i in [*gen_eos, tok.eos_token_id] if i is not None}))
    be.added_tokens = dict(tok.get_added_vocab())
    be.vocab_size = len(tok)
    be.embed_size = model_config.get("vocab_size", 0)
    be.chat_template = tok.chat_template
    be._config = model_config


class _HFTokenizerMixin:
    def encode(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def render_chat(self, messages):
        if not self.tok.chat_template:
            return None
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def config(self):
        return self._config


def _jsonable(d):
    return {k: sorted(v) if isinstance(v, set) else v for k, v in d.items()}


def fake_quantize(model, quant):
    """Weight-only round-trip quantization of every 2-D Linear/Conv1D weight except lm_head and
    LoRA factors. Simulates accuracy loss on CPU; gives no speedup."""
    import torch

    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if (not isinstance(w, torch.Tensor) or w.dim() != 2 or isinstance(mod, torch.nn.Embedding)
                or name.endswith("lm_head") or "lora_" in name):
            continue
        with torch.no_grad():
            w.copy_(_fq(w.float(), quant).to(w.dtype))


def _fq(w, quant):
    import torch

    if quant == "int8":  # symmetric per-row
        s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
        return (w / s).round().clamp(-127, 127) * s
    if quant == "fp8":  # e4m3, per-tensor scale
        s = w.abs().amax().clamp(min=1e-8) / 448
        return (w / s).to(torch.float8_e4m3fn).float() * s
    if quant == "awq":  # ponytail: plain asymmetric int4 g128 RTN, no activation-aware scaling
        g = 128 if w.shape[1] % 128 == 0 else w.shape[1]
        x = w.reshape(-1, g)
        lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
        s = ((hi - lo) / 15).clamp(min=1e-8)
        return (((x - lo) / s).round().clamp(0, 15) * s + lo).reshape(w.shape)
    raise ValueError(quant)


class HFBackend(_HFTokenizerMixin, Backend):
    name = "hf"

    def __init__(self, model, adapter=None, quant="none", tp=1, dtype="float32"):
        if not _has("torch", "transformers"):
            raise BackendUnavailable("transformers not installed (pip install '.[hf]')")
        if tp != 1:
            raise BackendUnavailable("transformers backend runs tp=1 only")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model)
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype))
        cfg = m.config.to_dict()
        gen_eos = m.generation_config.eos_token_id
        self._adapter = None
        if adapter:
            if not _has("peft"):
                raise BackendUnavailable("peft not installed (pip install '.[hf]')")
            from peft import PeftModel

            m = PeftModel.from_pretrained(m, adapter)
            self._adapter = _jsonable(m.peft_config["default"].to_dict())
        if quant != "none":
            fake_quantize(m, quant)
        self.model = m.to(self.device).eval()
        _hf_view(self, tok, cfg, gen_eos)
        self.embed_size = self.model.get_input_embeddings().weight.shape[0]
        self._pad = self.pad_id if self.pad_id is not None else self.eos_id

    def adapter_config(self):
        return self._adapter

    def _generate(self, ids, mask, max_new, **kw):
        with self.torch.no_grad():
            return self.model.generate(
                input_ids=ids.to(self.device), attention_mask=mask.to(self.device), max_new_tokens=max_new,
                do_sample=False, num_beams=1, eos_token_id=list(self.gen_eos_ids), pad_token_id=self._pad, **kw)

    def greedy(self, ids, max_new, k):
        t = self.torch.tensor([ids])
        out = self._generate(t, self.torch.ones_like(t), max_new, output_logits=True, return_dict_in_generate=True)
        steps = []
        for tok, logits in zip(out.sequences[0, len(ids):].tolist(), out.logits):
            v, i = self.torch.log_softmax(logits[0].float(), -1).topk(k)
            steps.append(Step(tok, list(zip(i.tolist(), v.tolist()))))
        return steps

    def timed_batch(self, batch, max_new):
        from transformers import LogitsProcessor, LogitsProcessorList

        torch, stamps = self.torch, []

        class Stamp(LogitsProcessor):  # runs once per decode step, right after the forward pass
            def __call__(self, input_ids, scores):
                if scores.is_cuda:
                    torch.cuda.synchronize()
                stamps.append(time.perf_counter())
                return scores

        L = max(map(len, batch))
        ids = torch.tensor([[self._pad] * (L - len(x)) + x for x in batch])  # left padding
        mask = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in batch])
        t0 = time.perf_counter()
        seq = self._generate(ids, mask, max_new, logits_processor=LogitsProcessorList([Stamp()]))
        wall = time.perf_counter() - t0
        reqs = []
        for row in seq[:, L:].tolist():
            n = next((i + 1 for i, t in enumerate(row) if t in self.gen_eos_ids), len(row))
            reqs.append(Timing(stamps[0] - t0, [b - a for a, b in zip(stamps[: n - 1], stamps[1:n])], n))
        return BatchResult(wall, reqs)


# --------------------------------------------------------------------------- vllm / sglang

def _need_gpu(pkg):
    if not _has(pkg):
        raise BackendUnavailable(f"{pkg} not installed (pip install '.[{pkg}]')")
    import torch

    if not torch.cuda.is_available():
        raise BackendUnavailable("no CUDA GPU")


def _quant_target(model, quant, quant_checkpoints, online):
    """(checkpoint path, engine quantization arg) for a quant mode."""
    if quant == "none":
        return model, None
    if quant in (quant_checkpoints or {}):
        return quant_checkpoints[quant], None  # engine reads quantization_config from the checkpoint
    if quant in online:
        return model, quant
    raise BackendUnavailable(f"{quant} needs a pre-quantized checkpoint (--quant-checkpoint {quant}=PATH)")


def _gen_eos(path):
    from transformers import GenerationConfig

    try:
        return GenerationConfig.from_pretrained(path).eos_token_id
    except OSError:
        return None


class VLLMBackend(_HFTokenizerMixin, Backend):
    name = "vllm"

    def __init__(self, model, adapter=None, quant="none", tp=1, concurrency=256, quant_checkpoints=None):
        _need_gpu("vllm")
        from transformers import AutoConfig
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        path, qarg = _quant_target(model, quant, quant_checkpoints, online={"fp8"})
        self.SamplingParams = SamplingParams
        self.llm = LLM(model=path, quantization=qarg, tensor_parallel_size=tp, max_num_seqs=concurrency,
                       enable_lora=bool(adapter), max_lora_rank=64 if adapter else 16, seed=0)
        self.lora = LoRARequest("adapter", 1, adapter) if adapter else None
        _hf_view(self, self.llm.get_tokenizer(), AutoConfig.from_pretrained(path).to_dict(), _gen_eos(path))

    def capabilities(self):
        from vllm import ModelRegistry

        try:
            from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS as methods
        except ImportError:
            methods = None
        return {"engine": "vllm", "archs": set(ModelRegistry.get_supported_archs()), "rope_types": ROPE_TYPES,
                "lora_modules": LORA_LINEAR, "max_lora_rank": 512, "dora": False, "modules_to_save": False,
                "quant_methods": set(methods) if methods else None}

    def _sp(self, max_new, k=None):
        return self.SamplingParams(temperature=0.0, max_tokens=max_new, logprobs=k,
                                   stop_token_ids=list(self.gen_eos_ids))

    def greedy(self, ids, max_new, k):
        out = self.llm.generate([{"prompt_token_ids": ids}], self._sp(max_new, k),
                                lora_request=self.lora, use_tqdm=False)[0].outputs[0]
        return [Step(t, sorted(((i, lp.logprob) for i, lp in d.items()), key=lambda x: -x[1])[:k])
                for t, d in zip(out.token_ids, out.logprobs)]

    def timed_batch(self, batch, max_new):
        t0 = time.perf_counter()
        outs = self.llm.generate([{"prompt_token_ids": x} for x in batch], self._sp(max_new),
                                 lora_request=self.lora, use_tqdm=False)
        wall = time.perf_counter() - t0
        reqs = []
        for o in outs:
            m, n = o.metrics, len(o.outputs[0].token_ids)
            first = getattr(m, "first_token_time", None) if m else None
            if first:
                ttft = first - m.arrival_time
                reqs.append(Timing(ttft, [(m.last_token_time - first) / max(n - 1, 1)] * (n - 1), n))
            else:  # V1 engine without request metrics: no per-request split available
                reqs.append(Timing(None, [], n))
        return BatchResult(wall, reqs)

    def close(self):
        import gc

        import torch

        del self.llm
        gc.collect()
        torch.cuda.empty_cache()


class SGLangBackend(_HFTokenizerMixin, Backend):
    name = "sglang"

    def __init__(self, model, adapter=None, quant="none", tp=1, concurrency=256, quant_checkpoints=None):
        _need_gpu("sglang")
        import sglang as sgl
        from transformers import AutoConfig, AutoTokenizer

        path, qarg = _quant_target(model, quant, quant_checkpoints, online={"fp8"})
        self.adapter = adapter
        self.engine = sgl.Engine(model_path=path, tp_size=tp, quantization=qarg, max_running_requests=concurrency,
                                 lora_paths=[adapter] if adapter else None, random_seed=0, log_level="error")
        _hf_view(self, AutoTokenizer.from_pretrained(path), AutoConfig.from_pretrained(path).to_dict(), _gen_eos(path))

    def capabilities(self):
        try:
            from sglang.srt.models.registry import ModelRegistry

            archs = set(ModelRegistry.get_supported_archs())
        except ImportError:
            archs = None
        return {"engine": "sglang", "archs": archs, "rope_types": ROPE_TYPES, "lora_modules": LORA_LINEAR,
                "max_lora_rank": 256, "dora": False, "modules_to_save": False, "quant_methods": None}

    def _sp(self, max_new):
        return {"temperature": 0.0, "max_new_tokens": max_new, "stop_token_ids": list(self.gen_eos_ids)}

    def greedy(self, ids, max_new, k):
        r = self.engine.generate(input_ids=ids, sampling_params=self._sp(max_new), return_logprob=True,
                                 top_logprobs_num=k, lora_path=self.adapter)
        meta = r["meta_info"]
        return [Step(tok[1], [(i, lp) for lp, i, *_ in top])
                for tok, top in zip(meta["output_token_logprobs"], meta["output_top_logprobs"])]

    def timed_batch(self, batch, max_new):
        t0 = time.perf_counter()
        outs = self.engine.generate(input_ids=batch, sampling_params=self._sp(max_new),
                                    lora_path=[self.adapter] * len(batch) if self.adapter else None)
        wall = time.perf_counter() - t0
        return BatchResult(wall, [Timing(None, [], o["meta_info"]["completion_tokens"]) for o in outs])

    def close(self):
        self.engine.shutdown()


def load_backend(spec, model=None, adapter=None, quant="none", tp=1, concurrency=8, gpu=None,
                 quant_checkpoints=None, sim_params=8e9):
    """spec: 'toy[:flag+flag]', 'hf', 'vllm' or 'sglang'. Raises BackendUnavailable to skip cleanly."""
    if quant not in QUANTS:
        raise ValueError(f"quant must be one of {QUANTS}")
    name, _, flags = spec.partition(":")
    if name == "toy":
        return ToyBackend(flags.split("+"), quant, tp, gpu, sim_params)
    if name == "hf":
        return HFBackend(model, adapter, quant, tp)
    if name == "vllm":
        return VLLMBackend(model, adapter, quant, tp, concurrency, quant_checkpoints)
    if name == "sglang":
        return SGLangBackend(model, adapter, quant, tp, concurrency, quant_checkpoints)
    raise ValueError(f"unknown backend {spec!r}")
