import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

from checkpoint_parity_lab.cli import main

TRAFFIC = os.path.join(os.path.dirname(__file__), "..", "examples", "traffic.jsonl")
HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


def run_cli(*args):
    out = tempfile.mkdtemp()
    with contextlib.redirect_stdout(io.StringIO()) as buf, contextlib.redirect_stderr(io.StringIO()):
        code = main([*args, "--traffic", TRAFFIC, "--out-dir", out])
    return code, out, buf.getvalue()


def read(path):
    with open(path) as f:
        return f.read()


def run_emitted(path):
    """Execute every test_ function of an emitted compat file; returns {name: PASS|SKIP|FAIL}."""
    spec = importlib.util.spec_from_file_location("emitted", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = {}
    for name in dir(mod):
        if name.startswith("test_"):
            try:
                getattr(mod, name)()
                res[name] = "PASS"
            except unittest.SkipTest:
                res[name] = "SKIP"
            except AssertionError:
                res[name] = "FAIL"
    return res


class ToyEndToEnd(unittest.TestCase):
    def test_all(self):
        code, out, md = run_cli("all", "--model", "toy", "--reference", "toy", "--engines",
                                "toy,toy:chat-template,vllm,sglang", "--concurrency", "1,4", "--tp", "1,2",
                                "--quant", "none,fp8,int8")
        self.assertEqual(code, 1)  # the injected template bug fails parity
        d = os.path.join(out, "toy")
        res = json.loads(read(os.path.join(d, "results.json")))
        status = {p["engine"]: p["status"] for p in res["parity"]}
        self.assertEqual(status, {"toy": "PASS", "toy:chat-template": "FAIL", "vllm": "SKIP", "sglang": "SKIP"})
        self.assertEqual(len(res["sweep"]), 12)
        self.assertIsNotNone(res["recommendation"])
        self.assertIn("## Serving sweep", md)
        self.assertEqual(read(os.path.join(d, "report.md")).strip(), md.strip())
        emitted = run_emitted(os.path.join(d, "test_compat_toy.py"))
        self.assertEqual(emitted["test_engine_toy"], "PASS")
        self.assertEqual(emitted["test_engine_toy_chat_template"], "SKIP")  # known incompatible
        self.assertEqual(emitted["test_engine_vllm"], "SKIP")
        self.assertNotIn("FAIL", emitted.values())

    def test_parity_passes_with_clean_engine(self):
        code, _, _ = run_cli("parity", "--model", "toy", "--reference", "toy", "--engines", "toy:numerics")
        self.assertEqual(code, 0)

    def test_missing_reference_exits_2(self):
        if HAS_HF:
            self.skipTest("transformers installed")
        code, _, _ = run_cli("parity", "--reference", "hf")
        self.assertEqual(code, 2)


@unittest.skipUnless(HAS_HF, "needs the [hf] extra (torch + transformers)")
class TransformersCPU(unittest.TestCase):
    """Real Transformers backend on CPU with sshleifer/tiny-gpt2 (downloads ~2 MB)."""

    MODEL = os.environ.get("CPL_TEST_MODEL", "sshleifer/tiny-gpt2")

    def test_all_hf_vs_hf(self):
        code, out, md = run_cli("all", "--model", self.MODEL, "--engines", "hf,vllm,sglang",
                                "--concurrency", "1,4", "--quant", "none,int8,fp8,awq", "--max-new", "8")
        self.assertEqual(code, 0, md)
        from checkpoint_parity_lab.report import slug

        d = os.path.join(out, slug(self.MODEL))
        res = json.loads(read(os.path.join(d, "results.json")))
        hf = res["parity"][0]
        self.assertEqual(hf["status"], "PASS")
        self.assertEqual(hf["summary"]["exact"], hf["summary"]["n"])
        ok = [r for r in res["sweep"] if r["status"] == "ok"]
        self.assertEqual(len(ok), 8)
        self.assertTrue(all(r["ttft_p50_ms"] > 0 and r["tok_per_s"] > 0 for r in ok))
        self.assertTrue(all(r["agreement"] == 1.0 for r in ok if r["quant"] == "none"))
        emitted = run_emitted(os.path.join(d, f"test_compat_{slug(self.MODEL)}.py"))
        self.assertEqual(emitted["test_engine_hf"], "PASS")
        self.assertEqual(emitted["test_reference_prompt_ids_and_greedy_tokens"], "PASS")

    def test_fake_quant_changes_weights(self):
        from checkpoint_parity_lab.backends import HFBackend

        base, q = HFBackend(self.MODEL), HFBackend(self.MODEL, quant="awq")
        w0 = [p for n, p in base.model.named_parameters() if p.dim() == 2 and "wte" not in n and "wpe" not in n]
        w1 = [p for n, p in q.model.named_parameters() if p.dim() == 2 and "wte" not in n and "wpe" not in n]
        self.assertTrue(any((a - b).abs().max() > 0 for a, b in zip(w0, w1)))


if __name__ == "__main__":
    unittest.main()
