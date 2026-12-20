import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bpe import BPE
from curriculum import curriculum_batches, load_curriculum, plan_curriculum
from datareader import TokenizedDataReader


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "corpus"
        (self.root / "books").mkdir(parents=True)
        self.files = [self.root / "books" / name for name in ("a.txt", "b.txt")]
        self.path = self.root.parent / "schedule.json"
        self.stages = [{"at": 0, "add": ["books"]},
                       {"at": "25%", "add": ["books/a.txt"]}]
        self.path.write_text(json.dumps(self.stages))

    def test_exact_file_overrides_directory_and_cache_restores_offsets(self):
        stages, groups = load_curriculum(self.path, self.root, list(map(str, self.files)))
        self.assertEqual(groups, [[str(self.files[1])], [str(self.files[0])]])
        bpe = BPE(vocab_size=32)
        bpe.add_corpus("hello world")
        bpe.train()
        for file in self.files:
            file.write_text("hello world " * 30)
        options = dict(files=groups[0] + groups[1], cache=True, stage_file_ends=[1, 2])
        reader = TokenizedDataReader(self.root, bpe, 3, **options)
        size = len(reader._tokens)
        self.assertEqual(reader.stage_token_ends, [size // 2, size])
        with patch.object(TokenizedDataReader, "_build_cache", side_effect=AssertionError):
            cached = TokenizedDataReader(self.root, bpe, 3, **options)
        self.assertEqual(cached.stage_token_ends, reader.stage_token_ends)
        self.assertEqual(plan_curriculum(stages, cached.stage_token_ends, 4, 1)[0][1], size // 8)

    def test_boundary_windows_partial_batch_and_resume(self):
        class Reader:
            def windows(self):
                return np.arange(60).reshape(15, 4)

        stages = self.stages + [{"at": 5, "add": ["extra"]}]
        plan = plan_curriculum(stages, [19, 47, 60], 4, 2)
        self.assertEqual(plan, [(0, 4), (2, 11), (5, 15)])
        def batches(skip, epoch=0):
            return [batch.tolist() for batch in curriculum_batches(Reader(), plan, 2, epoch, skip)]
        full = batches(0)
        self.assertEqual(len(full[-1]), 1)
        self.assertLess(np.max(full[:2]), 16)
        self.assertLess(np.max(full[:5]), 44)
        for epoch in (0, 1):
            all_batches = batches(0, epoch)
            self.assertEqual(sorted(n for batch in all_batches for row in batch for n in row), list(range(60)))
            for skip in (1, 2, 4, 6, 8):
                self.assertEqual(batches(skip, epoch), all_batches[skip:])

    def test_invalid_schedules(self):
        with self.assertRaisesRegex(ValueError, "too late"):
            plan_curriculum(self.stages, [4, 60], 4, 2)
        with self.assertRaisesRegex(ValueError, "increase"):
            plan_curriculum(self.stages, [4, 8], 4, 2)
        with self.assertRaisesRegex(ValueError, "covers"):
            load_curriculum(self.path, self.root, self.files + [self.root / "other.txt"])
        with self.assertRaisesRegex(ValueError, "matched"):
            load_curriculum(self.path, self.root, self.files[1:])
