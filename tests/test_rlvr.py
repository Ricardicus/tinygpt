from collections import Counter
import io
import json
from pathlib import Path
import tempfile
import unittest

from other.benchmark_rlvr import evaluate, summarize
from other.generate_rlvr_dataset import generate, knowledge_facts
from rlvr import prompt_for, read_questions, reward


class RLVRTests(unittest.TestCase):
    def test_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "rlvr"
            generate(root, 500, 140, 140)
            larger = Path(d) / "larger"
            generate(larger, 600, 140, 140)
            with self.assertRaises(FileExistsError):
                generate(root, 1, 1, 1)
            seen = set()
            for split in ("train", "validation", "test"):
                file = root / f"{split}.jsonl"
                if split != "train":
                    self.assertEqual(file.read_bytes(), (larger / file.name).read_bytes())
                rows = list(read_questions(file))
                self.assertEqual(len(Counter(r["task"] for r in rows)), 10)
                for row in rows:
                    prompt = prompt_for(row)
                    self.assertNotIn(prompt, seen)
                    seen.add(prompt)
                    self.assertTrue(prompt.endswith("\n\n### Response\n"))
                    self.assertEqual(reward(row, ""), 0)
                    self.assertEqual(reward(row, row["answers"][0] + " or something else"), 0)
                    if row["task"] in ("reading", "unanswerable"):
                        self.assertTrue(prompt.startswith("### Context\n"))
                        self.assertEqual(row["answers"][0] in row["context"], row["task"] == "reading")

    def test_factual_splits_and_topic_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "facts"
            mixed = Path(d) / "mixed"
            generate(mixed, 10, 10, 10)
            manifest = generate(root, facts_only=True)
            self.assertEqual(generate(root, facts_only=True), manifest)
            with self.assertRaisesRegex(FileExistsError, "mode"):
                generate(root)
            seen = set()
            tasks = {"history", "geography", "literature", "chemistry"}
            for file in root.glob("*.jsonl"):
                rows = list(read_questions(file))
                self.assertEqual({row["task"] for row in rows[:4]}, tasks)
                prompts = {prompt_for(row) for row in rows}
                self.assertEqual(len(prompts), len(rows))
                self.assertFalse(seen & prompts)
                seen.update(prompts)
                for row in rows:
                    self.assertFalse(row["context"])
                    self.assertIn(row["task"], tasks)
                    for answer in row["answers"]:
                        self.assertEqual(reward(row, answer + "."), 1)
                for row in read_questions(mixed / file.name):
                    if row["task"] in tasks:
                        self.assertIn(prompt_for(row), prompts)

    def test_expanded_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "expanded"
            original = Path(d) / "original"
            generate(original, facts_only=True)
            manifest = generate(root, expanded=True)
            self.assertEqual(generate(root, expanded=True), manifest)
            with self.assertRaisesRegex(FileExistsError, "mode"):
                generate(root, facts_only=True)
            seen, contexts = set(), set()
            for split in ("train", "validation", "test"):
                file = root / f"{split}.jsonl"
                rows = list(read_questions(file))
                prompts = {prompt_for(r) for r in rows}
                self.assertEqual(len(prompts), len(rows))
                self.assertTrue(seen.isdisjoint(prompts))
                seen.update(prompts)
                scenes = {r["context"] for r in rows if r["context"]}
                self.assertTrue(contexts.isdisjoint(scenes))
                contexts.update(scenes)
                sources = list(read_questions(original / file.name))
                self.assertTrue(set(map(prompt_for, sources)) <= prompts)
                queries = {r["instruction"].split("? Reply only")[0] for r in sources}
                checks = Counter()
                for r in rows:
                    task, answer = r["task"], r["answers"][0]
                    self.assertFalse(reward(r, ""))
                    if task == "fact_check":
                        self.assertIn(r["instruction"].split("? Is the proposed")[0], queries)
                        checks[answer] += 1
                    elif task == "two_part":
                        first, second, _ = r["instruction"].split("? ")
                        self.assertIn(first, queries)
                        self.assertIn(second, queries)
                        self.assertFalse(reward(r, answer.split(";")[0]))
                    elif task == "symbols":
                        self.assertFalse(reward(r, answer.swapcase()))
                    elif task == "premise":
                        person = r["instruction"].split()[3]
                        phrase = "watched" if answer == "None" else "won " + answer
                        self.assertIn(person + " " + phrase, r["context"])
                self.assertEqual(checks, {"Yes": len(sources), "No": len(sources)})
                counts = manifest["splits"][split]
                self.assertEqual(counts["reading"], counts["unanswerable"])
                self.assertEqual(len(counts), 14)

    def test_knowledge_bank(self):
        rows = list(knowledge_facts())
        self.assertGreaterEqual(len(rows), 5000)
        self.assertEqual(len({r["source_id"] for r in rows}), len(rows))
        self.assertEqual(len(set(map(prompt_for, rows))), len(rows))
        examples = {r["source_id"]: r for r in rows}
        for source, answer in [("Q937", "Physics"), ("pg:12", "Lewis Carroll"),
                               ("Q2005", "Brendan Eich"), ("moma:78311", "Pablo Picasso")]:
            row = examples[source]
            self.assertEqual(reward(row, answer), 1)
            self.assertEqual(reward(row, answer + " or something else"), 0)
            self.assertNotIn(source, prompt_for(row))
        with tempfile.TemporaryDirectory() as d:
            bank = Path(d) / "facts.tsv"
            header = "relation\tsource_id\tsubject\tanswers\n"
            first = "city\tne:1\tSão Paulo\tBrazil\n"
            for bad in ["city\tne:2\tSao Paulo\tBrazil", "city\tne:1\tMalmo\tSweden",
                        "battle\tQ1\tBattle of Example\twrong", "city\tne:2\tMissing field"]:
                bank.write_text(header + first + bad + "\n")
                with self.assertRaises(ValueError):
                    list(knowledge_facts(bank))

    def test_knowledge_split_stability(self):
        with tempfile.TemporaryDirectory() as d:
            bank, combined, old = [Path(d) / x for x in ("bank", "combined", "old")]
            manifest = generate(bank, knowledge=True)
            self.assertEqual(generate(bank, knowledge=True), manifest)
            generate(old, expanded=True)
            generate(combined, knowledge=True, expanded=True)
            seen = set()
            for file in bank.glob("*.jsonl"):
                standalone = list(read_questions(file))
                combined_rows = list(read_questions(combined / file.name))
                original = list(read_questions(old / file.name))
                self.assertEqual({r["source_id"] for r in standalone},
                                 {r["source_id"] for r in combined_rows if "source_id" in r})
                prompts = set(map(prompt_for, combined_rows))
                self.assertEqual(len(prompts), len(combined_rows))
                self.assertEqual(prompts, set(map(prompt_for, original)) | set(map(prompt_for, standalone)))
                self.assertTrue(seen.isdisjoint(prompts))
                seen.update(prompts)
            with self.assertRaisesRegex(FileExistsError, "knowledge"):
                generate(old, expanded=True, knowledge=True)

    def test_existing_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "rlvr"
            manifest = generate(root, 10, 10, 10)
            before = {p: p.stat().st_mtime_ns for p in root.iterdir()}
            self.assertEqual(generate(root, 10, 10, 10), manifest)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in root.iterdir()})
            with self.assertRaisesRegex(FileExistsError, "seed"):
                generate(root, 10, 10, 10, seed=7)
            train = root / "train.jsonl"
            train.write_text("")
            with self.assertRaisesRegex(FileExistsError, "manifest"):
                generate(root, 10, 10, 10)
            self.assertEqual(train.read_text(), "")

    def test_rewards(self):
        for verifier, answer, accepted, rejected in [
            ("integer", "4", " +04 ", "4.0"),
            ("integer", "1945", "1945!", "1945.0"),
            ("exact", "Oslo", "Oslo.\n", "Oslo. Paris."),
            ("exact", "Unknown", "Unknown?", "Unknown city"),
            ("exact", "Washington, D.C.", "Washington, D.C.", "Washington"),
            ("literal", "AT", "AT", "AT."),
            ("json_array", "[1, 2]", "[1,2]", "[1,2]."),
            ("integer", "4", "4", "3 + 1 = 4"),
            ("exact", "Oslo", " OSLO\n", "Oslo or Paris"),
            ("literal", "AT", "AT", "at"),
            ("json_array", "[1, 2]", "[1,2]", "[true,2]"),
            ("json_array", "[1, 2]", "[1, 2]", "[2,1]"),
        ]:
            row = {"verifier": verifier, "answers": [answer]}
            self.assertEqual(reward(row, accepted), 1)
            self.assertEqual(reward(row, rejected), 0)
        with self.assertRaises(ValueError):
            reward({"verifier": "bogus", "answers": ["a"]}, "a")

    def test_benchmark(self):
        row = dict(task="geography", instruction="Capital of Norway?", context="",
                   answers=["Oslo"], verifier="exact")
        self.assertEqual(prompt_for(row), "### Instruction\nCapital of Norway?\n\n### Response\n")
        responses = iter(["Paris.", "Oslo."])
        log = io.StringIO()
        evaluate([row], lambda prompt: next(responses), 2, log)
        self.assertEqual(json.loads(log.getvalue())["rewards"], [0, 1])
        summary = summarize([[1, 0], [1, 1], [0, 0], [0, 0]])
        self.assertIn("pass@1 37.50%", summary)
        self.assertIn("pass@2 50.00%", summary)
        self.assertIn("mixed 25.00%", summary)
