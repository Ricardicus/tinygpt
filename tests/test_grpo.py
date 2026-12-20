import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from bpe import BPE
from grpo import Rollout, normalize, objective, response_logps, sample
from main import main, save_checkpoint
from rlvr import prompt_for
from tinygpt import TinyGPT


class GRPOTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = dict(instruction="Q", context="", answers=["a"], verifier="exact", task="letter")
        self.validation = dict(self.row, instruction="V")
        for file, row in (("train", self.row), ("val", self.validation)):
            (self.root / file).write_text(json.dumps(row) + "\n")
        self.tok = BPE(vocab_size=64, lower_case=False)
        self.tok.add_corpus(prompt_for(self.row) + prompt_for(self.validation) + "a b !")
        self.tok.train()
        self.tok.save(str(self.root / "tok"))
        self.a, self.b, self.stop = [self.tok.encode(x)[0] for x in "ab!"]
        torch.manual_seed(7)
        self.cfg = dict(vocab_size=64, context_length=64, d_model=8, n_heads=2, num_layers=1, qk_norm=True)
        self.model = TinyGPT(**self.cfg)
        torch.save(dict(model_state_dict=self.model.state_dict(), config=self.cfg,
                        response_end_marker="!", eod_id=self.tok.eod_id), self.root / "base")
        self.argv = ["rlvr", "--base-model", str(self.root / "base"), "--output", str(self.root / "out"),
                     "--data", str(self.root / "train"), "--validation-data", str(self.root / "val"),
                     "--tokenizer", str(self.root / "tok"), "--device", "cpu", "--max-new-tokens", "1",
                     "--lr", "0.001", "--epochs", "1", "--batch-size", "1", "--group-size", "2",
                     "--log-rollouts", str(self.root / "log")]

    def test_temperature_and_stop_token(self):
        args = SimpleNamespace(temperature=0.6, device="cpu", max_new_tokens=5, use_kv_cache=True)
        with patch("torch.multinomial", side_effect=[torch.tensor([[t]]) for t in (self.a, self.stop)]):
            r = sample(self.model, self.tok, "!", self.row, args)
        self.assertEqual(r.tokens, [self.a, self.stop])
        self.assertEqual(r.response, "a")
        self.assertEqual(r.score, 1)
        self.assertFalse(r.old_logps.requires_grad)
        lp = response_logps(self.model, r, args.temperature)
        torch.testing.assert_close(lp, r.old_logps)
        self.assertTrue(lp.requires_grad)

    def test_clipping_and_normalization(self):
        win, lose = [Rollout([], [], "", s, torch.zeros(1), 0) for s in (1, 0)]
        self.assertTrue(normalize([win, lose]))
        self.assertEqual([win.advantage, lose.advantage], [1, -1])
        self.assertAlmostEqual(objective(torch.tensor([1.]), win, .2, 0).item(), -1.2)
        self.assertAlmostEqual(objective(torch.tensor([-1.]), lose, .2, 0).item(), .8)
        self.assertFalse(normalize([win, win]))
        self.assertEqual(win.advantage, 0)

    def test_training_and_periodic_saves(self):
        def margin(model):
            lp = model(torch.tensor([self.tok.encode(prompt_for(self.row))]))[0, -1]
            return (lp[self.a] - lp[self.b]).item()

        data = self.root / "train"
        data.write_text(data.read_text() + json.dumps(dict(self.row, instruction="QQ")) + "\n")
        with patch("torch.multinomial", side_effect=[torch.tensor([[t]]) for t in
                                                     (self.a, self.b, self.b, self.b)]), \
             patch("main.save_checkpoint", wraps=save_checkpoint) as save:
            main(self.argv + ["--kl-beta", ".01", "--policy-epochs", "2", "--save-every-steps", "1",
                              "--validation-every-steps", "1"])
        self.assertEqual(save.call_count, 2)
        out = torch.load(self.root / "out", weights_only=True)
        self.assertEqual(out["global_step"], 2)
        self.assertEqual(out["response_end_marker"], "!")
        restored = TinyGPT(**out["config"])
        restored.load_state_dict(out["model_state_dict"])
        self.assertGreater(margin(restored), margin(self.model))
        with (self.root / "out.progress.csv").open() as progress:
            rows = list(csv.DictReader(progress))
        self.assertEqual([r["optimizer_steps"] for r in rows], ["2", "2"])
        self.assertTrue(all(r["validation_accuracy"] for r in rows))
        self.assertEqual(rows[1]["epoch_percent"], "100.00")
        self.assertEqual(rows[1]["grad_norm"], "")
        first = json.loads((self.root / "log").read_text().splitlines()[0])
        self.assertEqual(first["advantages"], [1, -1])
        self.assertEqual(first["responses"], ["a", "b"])

    def test_no_signal_does_not_update(self):
        with patch("torch.multinomial", return_value=torch.tensor([[self.b]])):
            main(self.argv)
        out = torch.load(self.root / "out", weights_only=True)
        self.assertEqual(out["global_step"], 0)
        self.assertFalse(out["optimizer_state_dict"]["state"])
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, out["model_state_dict"][name]))

    def test_reject_overlap(self):
        (self.root / "val").write_text((self.root / "train").read_text())
        with self.assertRaises(SystemExit):
            main(self.argv)
        self.assertFalse((self.root / "out").exists())
