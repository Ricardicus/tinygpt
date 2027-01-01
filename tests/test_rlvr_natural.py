from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from other.generate_rlvr_dataset import generate, main, question
from other.rlvr_natural import naturalize
from rlvr import prompt_for, read_questions, reward


class NaturalRLVRTests(unittest.TestCase):
    @patch("other.generate_rlvr_dataset.generate")
    def test_cli_defaults(self, generate_mock):
        for args, folder, natural in [
            ([], "rlvr-expanded-knowledge-natural", True),
            (["--natural"], "rlvr-expanded-knowledge-natural", True),
            (["--expanded", "--knowledge"], "rlvr-expanded-knowledge-natural", True),
            (["--facts-only"], "rlvr-facts-natural", True),
            (["--no-natural"], "rlvr", False),
            (["--expanded", "--no-natural"], "rlvr-expanded", False),
            (["--train", "500"], "rlvr", False),
        ]:
            with self.subTest(args=args):
                main(args)
                options = generate_mock.call_args.kwargs
                self.assertEqual(options["output"], Path("datasets") / folder)
                self.assertEqual(options["natural"], natural)

    def test_sentences_are_checked_in_full(self):
        original = question("geography", "What is the capital of Norway? Reply only with the city name.", "Oslo")
        row, = naturalize([original], random.Random(42))
        for answer in ["Oslo.", "It’s Oslo!", "Oslo is the capital of Norway.",
                       "The capital of Norway is Oslo.", "The answer is Oslo"]:
            self.assertEqual(reward(row, answer), 1, answer)
        for answer in ["", "Oslo is the capital of Denmark.", "Oslo or Bergen",
                       "Oslo is not the capital of Norway.", "Oslo. Actually, it's Bergen.",
                       "The capital of Norway is Oslo. It is in Sweden."]:
            self.assertEqual(reward(row, answer), 0, answer)
        self.assertNotIn("Oslo", prompt_for(row))
        self.assertEqual(reward(original, "It is Oslo."), 0)

    def test_two_answers_in_order(self):
        row = dict(verifier="pair", answers=["Oslo; Paris"], parts=[
            dict(answers=["Oslo"], forms=["The capital of Norway is {}"]),
            dict(answers=["Paris"], forms=["{} is the capital of France"])])
        for answer in ["Oslo; Paris", "Oslo and Paris.", "Oslo, Paris", "1. Oslo\n2. Paris",
                       "The capital of Norway is Oslo. Paris is the capital of France.",
                       "Oslo\nParis"]:
            self.assertEqual(reward(row, answer), 1, answer)
        for answer in ["Paris; Oslo", "Oslo", "Oslo, Oslo", "Oslo or Paris",
                       "Oslo; Paris; Madrid", "Oslo; Paris. Actually, Berlin."]:
            self.assertEqual(reward(row, answer), 0, answer)
        row["parts"][0]["answers"] = ["Apple Inc.", "Apple"]
        self.assertEqual(reward(row, "Apple Inc.; Paris"), 1)
        self.assertEqual(reward(row, "Apple and Paris"), 1)

    def test_context_answers(self):
        original = question("reading", "What is Ada's job? Use only the context.", "artist",
                            context="Ada lives in Lima. Ada works as a artist.")
        single, pair = naturalize([original], random.Random(1))
        self.assertTrue(reward(single, "Ada is an artist."))
        self.assertTrue(reward(pair, "Ada lives in Lima and works as an artist."))
        self.assertFalse(reward(pair, "Ada lives in Lima."))
        self.assertFalse(reward(pair, "Bob lives in Lima and works as an artist."))

    def test_natural_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "natural"
            old = Path(d) / "old"
            generate(old, expanded=True, knowledge=True)
            meta = generate(root, natural=True)
            self.assertTrue(meta["knowledge"])
            self.assertTrue(meta["expanded"])
            with self.assertRaisesRegex(FileExistsError, "mode"):
                generate(old, expanded=True, knowledge=True, natural=True)
            seen = set()
            for file in root.glob("*.jsonl"):
                rows = list(read_questions(file))
                sources = {r["source_id"] for r in read_questions(old / file.name) if "source_id" in r}
                self.assertEqual(sources, {r["source_id"] for r in rows if "source_id" in r})
                for row in rows:
                    self.assertTrue(set(row.get("source_ids", [])) <= sources)
                    self.assertNotIn(prompt_for(row), seen)
                    seen.add(prompt_for(row))
                    self.assertFalse(reward(row, row["answers"][0] + " or something else"))
                    if row["verifier"] == "pair":
                        first, second = row["parts"]
                        self.assertFalse(reward(row, first["answers"][0]))
                        swapped = second["answers"][0] + "; " + first["answers"][0]
                        self.assertFalse(reward(row, swapped))
                self.assertLess(sum("reply only" in r["instruction"].lower() for r in rows), len(rows) * 0.05)
                self.assertGreater(sum(r["task"] == "two_part" for r in rows), len(rows) * 0.1)
