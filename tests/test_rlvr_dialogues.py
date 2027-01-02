from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import tempfile
import unittest

from chat_app.prompt import format_prompt
from other.generate_rlvr_dataset import generate, reading_pair
from rlvr import prompt_for, read_questions, reward


class DialogueTests(unittest.TestCase):
    def test_matched_reading_scenes(self):
        rng = random.Random(123)
        for _ in range(500):
            known, missing = reading_pair(rng)
            self.assertEqual(known["instruction"], missing["instruction"])
            self.assertEqual(Counter(known["context"].split()), Counter(missing["context"].split()))
            person = known["instruction"].split("?")[0].split()[-2].split("'")[0]
            job = "job?" in known["instruction"]
            pattern = person + (r" works as an? (\w+)" if job else r" lives in (\w+)")
            self.assertEqual(re.findall(pattern, known["context"]), known["answers"])
            self.assertFalse(re.search(pattern, missing["context"]))
            self.assertEqual(missing["answers"], ["Unknown"])

    def test_default_dialogues(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "dataset"
            generate(root, natural=True)
            histories = set()
            for split, expected in (("train", 3000), ("validation", 300), ("test", 300)):
                rows = list(read_questions(root / f"{split}.jsonl"))
                known = Counter()
                missing = Counter()
                conversations = [r for r in rows if r["task"] == "conversation"]
                self.assertEqual(len(conversations), expected)
                self.assertEqual(len({r["scenario"] for r in conversations}), 6)
                for row in rows:
                    if row["task"] in ("reading", "unanswerable"):
                        counts = known if row["task"] == "reading" else missing
                        counts[row["instruction"], tuple(sorted(re.findall(r"\w+", row["context"])))] += 1
                self.assertEqual(known, missing)
                self.assertTrue(known)
                paired = defaultdict(set)
                for row in conversations:
                    turns = row["context"].split("\n\n")
                    self.assertIn(len(turns), (2, 3, 4))
                    key = tuple(sorted(turns))
                    self.assertNotIn(key, histories)
                    histories.add(key)
                    messages = []
                    for turn in turns:
                        user, reply = turn.split("\nAnswer: ")
                        messages.extend([("user", user.removeprefix("Question: ")), ("assistant", reply)])
                    followup = row["instruction"].split("\n\n")[-1]
                    messages.append(("user", followup))
                    self.assertEqual(prompt_for(row), format_prompt(messages))
                    answer = row["answers"][0]
                    self.assertTrue(reward(row, answer))
                    self.assertFalse(reward(row, answer + " or something else"))
                    if row["scenario"] == "missing":
                        person = followup.split("?")[0].replace("'s", "").split()
                        target = person[2] if person[0] == "Where" else person[3]
                        city = re.search(rf"\b{target} lives in (\w+)", row["context"])
                        self.assertEqual(answer, city[1] if city else "Unknown")
                    words = tuple(sorted(re.findall(r"\w+", row["context"])))
                    paired[row["scenario"], followup, words].add(answer)
                self.assertTrue(all(len(answers) >= 2 for answers in paired.values()))
