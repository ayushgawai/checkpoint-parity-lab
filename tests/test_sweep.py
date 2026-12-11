import json
import os
import tempfile
import unittest

from checkpoint_parity_lab.backends import BackendUnavailable, load_backend
from checkpoint_parity_lab.sweep import GPUS, agreement, cost_per_mtok, load_traffic, pct, recommend, run_sweep

ITEMS = [{"prompt": "abc", "max_tokens": 8}, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}]


class Math(unittest.TestCase):
    def test_pct_nearest_rank(self):
        xs = list(range(1, 101))
        self.assertEqual(pct(xs, 50), 50)
        self.assertEqual(pct(xs, 95), 95)
        self.assertEqual(pct([7], 99), 7)
        self.assertIsNone(pct([], 50))

    def test_cost(self):
        # 1 GPU at $3.60/h producing 1000 tok/s -> 3.6M tok/h -> $1/Mtok
        self.assertAlmostEqual(cost_per_mtok(3.6, 1, 1000), 1.0)
        self.assertAlmostEqual(cost_per_mtok(3.6, 2, 1000), 2.0)
        self.assertIsNone(cost_per_mtok(3.6, 1, 0))

    def test_agreement(self):
        self.assertEqual(agreement([[1, 2, 3, 4]], [[1, 2, 3, 4]]), (1.0, 1.0))
        self.assertEqual(agreement([[1, 2, 3, 4]], [[1, 2, 9, 9]]), (0.5, 0.0))
        self.assertEqual(agreement([[1, 2]], [[1, 2, 3, 4]]), (0.5, 0.0))  # ran past the stop token


class Traffic(unittest.TestCase):
    def write(self, lines):
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines))
        self.addCleanup(os.remove, path)
        return path

    def test_loads_and_skips_blank_lines(self):
        path = self.write([json.dumps(ITEMS[0]), "", json.dumps(ITEMS[1])])
        self.assertEqual(load_traffic(path), ITEMS)

    def test_rejects_bad_rows(self):
        with self.assertRaises(ValueError):
            load_traffic(self.write([json.dumps({"text": "no prompt"})]))
        with self.assertRaises(ValueError):
            load_traffic(self.write([""]))


class Sweep(unittest.TestCase):
    def run_toy(self, gpu, quants, tps=(1,), concs=(1, 2), params=8e9):
        def make(quant, tp, conc):
            return load_backend("toy", quant=quant, tp=tp, concurrency=conc, gpu=GPUS[gpu], sim_params=params)
        return run_sweep(make, ITEMS, list(concs), list(tps), quants, GPUS[gpu], 8)

    def test_rows_and_quality(self):
        rows = self.run_toy("H100-80GB", ["none", "awq"])
        self.assertEqual(len(rows), 4)
        none = [r for r in rows if r["quant"] == "none"]
        self.assertTrue(all(r["agreement"] == 1.0 and r["quality_delta"] == 0.0 for r in none))
        self.assertTrue(all(r["tok_per_s"] > 0 and r["usd_per_mtok"] > 0 for r in rows))
        # larger static batch -> higher simulated throughput
        self.assertGreater(none[1]["tok_per_s"], none[0]["tok_per_s"])

    def test_skips_unsupported_fp8_and_oom(self):
        rows = self.run_toy("A100-80GB", ["fp8"], concs=(1,))
        self.assertTrue(rows[0]["status"].startswith("skip: GPU has no FP8"))
        rows = self.run_toy("L4-24GB", ["none"], concs=(1,), params=70e9)
        self.assertIn("OOM", rows[0]["status"])

    def test_recommend_respects_quality_floor(self):
        rows = [{"status": "ok", "usd_per_mtok": 0.5, "ttft_p50_ms": 1, "agreement": 0.5},
                {"status": "ok", "usd_per_mtok": 0.9, "ttft_p50_ms": 1, "agreement": 0.95},
                {"status": "skip: x"}]
        self.assertEqual(recommend(rows, 0.9)["usd_per_mtok"], 0.9)
        self.assertIsNone(recommend(rows, 0.99))

    def test_engine_backends_skip_cleanly(self):
        for spec in ("vllm", "sglang"):
            try:
                load_backend(spec, "sshleifer/tiny-gpt2")
            except BackendUnavailable as e:
                self.assertTrue(str(e))
            else:  # pragma: no cover - only on a GPU box with the extra installed
                pass


if __name__ == "__main__":
    unittest.main()
