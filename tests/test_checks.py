import unittest

from checkpoint_parity_lab.backends import LORA_LINEAR, ROPE_TYPES, Step, ToyBackend
from checkpoint_parity_lab.checks import check_chat_template, check_ops, check_tokenizer, diff_greedy, run_parity, \
    reference_outputs

ITEMS = [{"prompt": "Hello there", "max_tokens": 12},
         {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 12}]
CAPS = {"engine": "e", "archs": {"LlamaForCausalLM"}, "rope_types": ROPE_TYPES, "lora_modules": LORA_LINEAR,
        "max_lora_rank": 64, "dora": False, "modules_to_save": False, "quant_methods": {"fp8", "awq"}}
LLAMA = {"architectures": ["LlamaForCausalLM"]}


def steps(*rows):
    return [Step(r[0][0], list(r)) for r in rows]


class DiffGreedy(unittest.TestCase):
    def test_exact(self):
        a = steps([(1, -0.1), (2, -2.0)], [(3, -0.2), (4, -3.0)])
        d = diff_greedy(a, a, 0.1)
        self.assertTrue(d.exact)
        self.assertEqual(d.max_lp_diff, 0.0)
        self.assertEqual(d.topk_overlap, 1.0)

    def test_near_tie_flip(self):
        ref = steps([(1, -0.70), (2, -0.72)])
        cand = steps([(2, -0.69), (1, -0.71)])
        d = diff_greedy(ref, cand, 0.1)
        self.assertEqual(d.first_div, 0)
        self.assertTrue(d.near_tie)

    def test_real_divergence(self):
        ref = steps([(1, -0.1), (2, -3.0)])
        cand = steps([(2, -0.1), (1, -3.0)])
        d = diff_greedy(ref, cand, 0.1)
        self.assertFalse(d.near_tie)
        self.assertAlmostEqual(d.max_lp_diff, 2.9)

    def test_length_mismatch_is_divergence(self):
        ref = steps([(1, -0.1)])
        cand = steps([(1, -0.1)], [(5, -0.2)])
        d = diff_greedy(ref, cand, 0.1)
        self.assertFalse(d.exact)
        self.assertEqual(d.first_div, 1)
        self.assertFalse(d.near_tie)

    def test_logprobs_ignored_after_divergence(self):
        ref = steps([(1, -0.1)], [(2, -0.1)])
        cand = steps([(9, -0.05), (1, -0.15)], [(2, -5.0)])
        self.assertAlmostEqual(diff_greedy(ref, cand, 0.1).max_lp_diff, 0.05)


class Ops(unittest.TestCase):
    def status(self, config, adapter=None):
        return check_ops(config, adapter, CAPS)

    def test_clean(self):
        self.assertEqual(self.status(LLAMA, {"target_modules": ["q_proj", "v_proj"], "r": 16}).status, "PASS")

    def test_reference_caps_none(self):
        self.assertEqual(check_ops({"architectures": ["Anything"]}, None, None).status, "PASS")

    def test_unknown_arch(self):
        self.assertIn("architecture", self.status({"architectures": ["NewForCausalLM"]}).detail)

    def test_rope(self):
        c = self.status({**LLAMA, "rope_scaling": {"type": "fancy"}})
        self.assertEqual(c.status, "FAIL")
        self.assertIn("fancy", c.detail)

    def test_quant_method(self):
        self.assertEqual(self.status({**LLAMA, "quantization_config": {"quant_method": "hqq"}}).status, "FAIL")

    def test_remote_code_warns(self):
        self.assertEqual(self.status({**LLAMA, "auto_map": {"AutoModel": "x.Y"}}).status, "WARN")

    def test_lora_problems(self):
        for adapter, needle in [({"target_modules": ["embed_tokens"]}, "embed_tokens"),
                                ({"target_modules": ["q_proj"], "r": 128}, "rank"),
                                ({"target_modules": ["q_proj"], "use_dora": True}, "DoRA"),
                                ({"target_modules": ["q_proj"], "modules_to_save": ["lm_head"]}, "dropped")]:
            c = self.status(LLAMA, adapter)
            self.assertEqual(c.status, "FAIL", adapter)
            self.assertIn(needle, c.detail)

    def test_lora_regex_warns(self):
        self.assertEqual(self.status(LLAMA, {"target_modules": ".*proj"}).status, "WARN")
        self.assertEqual(self.status(LLAMA, {"target_modules": "all-linear"}).status, "PASS")


class ToyBugMatrix(unittest.TestCase):
    """Each injected bug must be caught by the check that targets it, and only real bugs fail."""

    def setUp(self):
        self.ref = ToyBackend()
        self.ref_out = reference_outputs(self.ref, ITEMS, 12, 5)

    def parity(self, flag):
        res = run_parity(self.ref, ToyBackend([flag] if flag else []), ITEMS, self.ref_out, 12, 5, 0.1)
        return res["status"], {c["name"]: c["status"] for c in res["checks"]}

    def test_clean_and_numerics_pass(self):
        for flag in ("", "numerics"):
            status, checks = self.parity(flag)
            self.assertEqual(status, "PASS", (flag, checks))

    def test_each_bug_hits_its_check(self):
        expected = {"no-bos": "tokenizer", "double-bos": "chat_template", "chat-template": "chat_template",
                    "eos": "tokenizer", "added-tokens": "tokenizer", "unsupported-op": "ops"}
        for flag, check in expected.items():
            status, checks = self.parity(flag)
            self.assertEqual(status, "FAIL", flag)
            self.assertEqual(checks[check], "FAIL", (flag, checks))

    def test_double_bos_warning(self):
        c = check_chat_template(self.ref, ToyBackend(["double-bos"]))
        self.assertIn("double BOS", c.detail)

    def test_tokenizer_embedding_overflow(self):
        cand = ToyBackend()
        self.ref.embed_size = self.ref.vocab_size - 1
        self.assertIn("embedding", check_tokenizer(self.ref, cand).detail)

    def test_missing_template_warns(self):
        self.ref.chat_template = None
        self.assertEqual(check_chat_template(self.ref, ToyBackend()).status, "WARN")


if __name__ == "__main__":
    unittest.main()
