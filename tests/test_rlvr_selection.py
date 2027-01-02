import json
from pathlib import Path
import random
import tempfile
import unittest

from rlvr import prompt_for
from rlvr_selection import QuestionSelector


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(context="", instruction=str(i), verifier="exact", answers=["yes"])
                     for i in range(20)]
        self.rng = random.Random(42)

    def test_priority_rotation_and_reclassification(self):
        selector = QuestionSelector(self.rows, exploration=0.25)
        selected, _, counts = selector.select(self.rng, 1)
        self.assertEqual(counts, {"unseen": 20})
        for i, row in enumerate(selected):
            scores = [1, 0] if i < 4 else [i % 2] * 2
            selector.observe(prompt_for(row), scores, 1)
        rechecked = set()
        for epoch in range(2, 6):
            selected, _, counts = selector.select(self.rng, epoch)
            self.assertEqual(len(selected), 8)
            self.assertEqual(counts["mixed"], 4)
            for row in selected:
                prompt = prompt_for(row)
                if selector.state[prompt] != "mixed":
                    self.assertNotIn(prompt, rechecked)
                    rechecked.add(prompt)
                    selector.observe(prompt, [0, 0], epoch)
        self.assertEqual(len(rechecked), 16)
        selector.observe(next(iter(rechecked)), [0, 1], 6)
        self.assertEqual(selector.select(self.rng, 7)[2]["mixed"], 5)

    def test_budget_and_unseen_coverage(self):
        for limit in [1, 3, 10, 40]:
            selector = QuestionSelector(self.rows, limit=limit, exploration=0.25)
            for epoch in range(1, 90):
                selected, _, _ = selector.select(self.rng, epoch)
                self.assertLessEqual(len(selected), limit)
                self.assertEqual(len(selected), len(set(map(prompt_for, selected))))
                for row in selected:
                    selector.observe(prompt_for(row), [1, 0], epoch)
            self.assertNotIn("unseen", selector.state.values())

    def test_history_matches_prompt_and_rescores_latest_responses(self):
        selector = QuestionSelector(self.rows)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "rollouts.jsonl"
            history = [dict(self.rows[0], responses=["yes", "yes"]),
                       dict(self.rows[0], responses=["yes", "no"], rewards=[0, 0]),
                       dict(self.rows[1], context="other", responses=["no", "no"])]
            log.write_text("".join(json.dumps(r) + "\n" for r in history))
            self.assertEqual(selector.load_history(log), 1)
            self.assertEqual(selector.state[prompt_for(self.rows[0])], "mixed")
            self.assertEqual(selector.state[prompt_for(self.rows[1])], "unseen")
            log.write_text(json.dumps(history[-1]))
            with self.assertRaisesRegex(ValueError, "no matching"):
                QuestionSelector(self.rows).load_history(log)
            log.write_text(json.dumps(dict(self.rows[0], responses=["yes"])))
            with self.assertRaisesRegex(ValueError, "two sampled"):
                selector.load_history(log)

    def test_uniform_groups_still_get_rechecked(self):
        selector = QuestionSelector(self.rows, exploration=0.15)
        for row in self.rows:
            selector.observe(prompt_for(row), [0, 0], 1)
        self.assertEqual(selector.select(self.rng, 2)[2], {"all_wrong": 3})
        for invalid in [0, -1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                QuestionSelector(self.rows, exploration=invalid)
        with self.assertRaises(ValueError):
            QuestionSelector(self.rows, limit=0)
        with self.assertRaises(ValueError):
            QuestionSelector(self.rows * 2)
