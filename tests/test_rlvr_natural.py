from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from other.generate_rlvr_dataset import generate, knowledge_facts, main, question
from other.rlvr_natural import naturalize
from rlvr import prompt_for, read_questions, reward


class NaturalRLVRTests(unittest.TestCase):
    @patch("other.generate_rlvr_dataset.generate")
    def test_cli_defaults(self, generate_mock):
        for args, folder, natural in [
            ([], "rlvr-expanded-knowledge-natural-v3", True),
            (["--natural"], "rlvr-expanded-knowledge-natural-v3", True),
            (["--expanded", "--knowledge"], "rlvr-expanded-knowledge-natural-v3", True),
            (["--facts-only"], "rlvr-facts-natural", True),
            (["--no-natural"], "rlvr-v2", False),
            (["--expanded", "--no-natural"], "rlvr-expanded-v2", False),
            (["--train", "500"], "rlvr-v2", False),
        ]:
            with self.subTest(args=args):
                main(args)
                options = generate_mock.call_args.kwargs
                self.assertEqual(options["output"], Path("datasets") / folder)
                self.assertEqual(options["natural"], natural)

    def test_science_and_everyday_facts(self):
        facts = [r for r in knowledge_facts(include_subject=True) if r["source_id"].startswith("local:")]
        rows = naturalize(facts, random.Random(42))
        singles = {r["source_id"]: r for r in rows if "source_id" in r}
        self.assertEqual(len(singles), len(facts))
        for key, answer in [
            ("life_science:004", "It's called photosynthesis."),
            ("physical_science:001", "The term is condensation."),
            ("earth_science:005", "Epicentre."),
            ("space:004", "Mercury"),
            ("measurement:001", "A barometer measures air pressure."),
            ("tools:002", "You can use a hammer."),
            ("kitchen:001", "I'd use a colander."),
            ("occupations:004", "A plumber installs and repairs household water pipes."),
            ("young_animals:001", "The young of a cat is called a kitten."),
            ("everyday:001", "A receipt."),
        ]:
            row = singles["local:" + key]
            self.assertTrue(reward(row, answer), key)
            self.assertFalse(reward(row, answer + " Or maybe something else."), key)
        self.assertTrue(any(r["verifier"] == "pair" for r in rows))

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

    def test_verified_claims_with_existing_sentence_keys(self):
        # Use the forms already stored in the December-compatible JSONL.
        book = dict(verifier="sentence", answers=["William Shakespeare"],
                    forms=["{} wrote Hamlet", '{} wrote "Hamlet"'])
        for answer in ["William Shakespeare wrote the book Hamlet.",
                       'The author of the book "Hamlet" is William Shakespeare.',
                       "Hamlet is written by William Shakespeare."]:
            self.assertTrue(reward(book, answer), answer)
        for answer in ["William Shakespeare wrote Macbeth.",
                       "The author of the book Hamlet is not William Shakespeare.",
                       "William Shakespeare wrote the book Hamlet in 1900."]:
            self.assertFalse(reward(book, answer), answer)
        pair = dict(verifier="pair", answers=["William Shakespeare; Mary Shelley"],
                    parts=[book, dict(answers=["Mary Shelley"], forms=["{} wrote Frankenstein"])])
        self.assertTrue(reward(pair, "William Shakespeare wrote the book Hamlet. "
                              "The author of Frankenstein is Mary Shelley."))
        self.assertFalse(reward(pair, "William Shakespeare wrote the book Frankenstein. "
                               "The author of Hamlet is Mary Shelley."))

    def test_year_only_verification_preserves_the_event(self):
        for prompt, year, claim in [
            ("In what year did the First Crusade capture Jerusalem?", "1099",
             "The First Crusade captured Jerusalem"),
            ("What year was the US Declaration of Independence adopted?", "1776",
             "The US Declaration of Independence was adopted"),
            ("I need the year for a timeline. In what year was Illinois admitted as a US state?",
             "1818", "Illinois was admitted to the Union"),
            ("In what year were the first modern Olympic Games held in Athens?", "1896",
             "The first modern Olympic Games were held in Athens"),
        ]:
            row = dict(task="history", instruction=prompt, verifier="sentence", answers=[year], forms=[])
            self.assertTrue(reward(row, f"{claim} in {year}."))
            self.assertFalse(reward(row, f"{claim} in {year}0."))
            self.assertFalse(reward(row, f"{claim} on January 1, {year}."))
            self.assertFalse(reward(row, f"Something else happened in {year}."))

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
