import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from tests import test_factfulness as runner


def options(**kwargs):
    return SimpleNamespace(**dict(dict(suite="expanded", category=None, exclude_rlvr=None,
                                       seed=42, limit=None, device="cpu", temperature=0.01,
                                       max_new_tokens=30, use_kv_cache=True, verbose=False), **kwargs))


class FactfulnessTests(unittest.TestCase):
    def test_inventory(self):
        cases = runner.select_cases(options())
        self.assertEqual(len(cases), 689)
        self.assertEqual(len(set(c.question for c in cases)), len(cases))
        self.assertEqual(len(set(c.completion for c in cases)), len(cases))
        for case in cases:
            self.assertFalse(runner.mentions(case, case.question), case)
            for answer in case.answers:
                self.assertTrue(runner.correct(case, answer + "."), case)
        self.assertEqual(len(runner.select_cases(options(suite="legacy"))), 39)
        small = runner.select_cases(options(limit=10))
        self.assertEqual(small, cases[:10])
        self.assertEqual(len({case.category for case in small}), 10)

    def test_exclude_both_directions(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            path.write_text(json.dumps(dict(instruction="What is the capital of Norway? Reply only with the city name.",
                                            answers=["Oslo"], verifier="exact")))
            cases = runner.select_cases(options(category=["capitals", "countries"], exclude_rlvr=path))
            self.assertFalse(any("Oslo" in c.question or "Norway" in c.question for c in cases))
            self.assertEqual(len(cases), 296)

    def test_mentions_are_not_assertions(self):
        cases = {c.question: c for c in runner.select_cases(options())}
        oslo = cases["What is the capital of Norway?"]
        for answer in (" oslo!", "Oslo is the capital of Norway.", "The capital of Norway is Oslo."):
            self.assertTrue(runner.correct(oslo, answer))
        for wrong in ("Oslo or Berlin", "It is not Oslo.", "Paris. Oslo is in Norway."):
            self.assertFalse(runner.correct(oslo, wrong))
            self.assertTrue(runner.mentions(oslo, wrong))
        self.assertFalse(runner.mentions(oslo, "Oslofjord"))
        year = cases["In what year did World War II end?"]
        self.assertFalse(runner.correct(year, "1945.5"))
        self.assertFalse(runner.mentions(year, "11945"))
        self.assertTrue(runner.correct(cases["Who wrote the book Pride and Prejudice?"],
                                       "Jane Austen wrote the book Pride and Prejudice."))

    def test_modes_strip_prompts_and_use_chat_marker(self):
        case = runner.Case("capitals", "The capital of Norway is", "What is the capital of Norway?", ("Oslo",))
        tokenizer = SimpleNamespace(encode=list, decode="".join, preserve_whitespace=True)
        for mode, marker in [("chat", "<end>"), ("completion", None)]:
            log = io.StringIO()
            with patch.object(runner, "generate", side_effect=lambda m, t, p, *a, **k: p + " Oslo.") as generate:
                self.assertEqual(runner.evaluate(None, tokenizer, "<end>", [case], mode, options(), log), 1)
            self.assertEqual(generate.call_args.kwargs["response_end_marker"], marker)
            record = json.loads(log.getvalue())
            self.assertEqual(record["response"], " Oslo.")
            self.assertEqual("### Instruction" in record["prompt"], mode == "chat")
