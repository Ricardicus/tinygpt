import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from bpe import BPE, getBPE
from corpus import text_chunks
from datareader import TextCorpusReader, TokenizedDataReader
from main import (DEFAULT_RESPONSE_END_MARKER, RESPONSE_MARKER, finetune_examples,
                  generate, parse_args)


class LeadingSpaceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "tokenizer.json"
        self.text = "in the  the\t the\r\nthe   "
        self.tok = getBPE([self.text], vocab_size=128, tokenizer_path=self.path,
                          bpe_part=1, verbose=False, bpe_leading_space=True)

    def test_roundtrip_and_legacy_default(self):
        self.assertFalse(parse_args([]).bpe_leading_space)
        self.assertTrue(parse_args(["--bpe-leading-space"]).bpe_leading_space)
        restored = getBPE([], tokenizer_path=self.path, verbose=False)
        self.assertEqual(restored.encode(" the"), [restored.vocab[" the"]])
        self.assertEqual(restored.encode("  the"), [restored.vocab[" "], restored.vocab[" the"]])
        self.assertEqual(restored.decode(restored.encode(self.text)), self.text)
        payload = json.loads(self.path.read_text())
        del payload["leading_space"]
        self.path.write_text(json.dumps(payload))
        restored.load(self.path)
        self.assertFalse(restored.leading_space)
        self.assertEqual(restored.encode(" the")[0], restored.vocab[" "])
        with self.assertRaisesRegex(ValueError, "fresh tokenizer"):
            getBPE([], tokenizer_path=self.path, bpe_leading_space=True)

    def test_chunking_matches_whole_document(self):
        path = self.root / "doc.txt"
        path.write_bytes(self.text.encode())
        for size in range(1, len(self.text) + 1):
            chunks = list(text_chunks(path, size, leading_space=True))
            self.assertEqual([i for c in chunks for i in self.tok.encode(c)],
                             self.tok.encode(self.text))
        text = "in the " * 12000
        path.write_text(text)
        raw = TextCorpusReader([path], leading_space=True)
        whole, streamed = BPE(leading_space=True), BPE(leading_space=True)
        whole.add_corpus(text)
        for chunk in raw:
            streamed.add_corpus(chunk)
        self.assertEqual(whole.word_freq, streamed.word_freq)

    def test_cache_identity_and_document_boundaries(self):
        first, second = "in the " * 12000, "the"
        (self.root / "1.txt").write_text(first)
        (self.root / "2.txt").write_text(second)

        def read():
            reader = TokenizedDataReader(self.root, self.tok, 8, cache=True,
                                         cache_path=self.root / "tokens.bin")
            return reader._tokens.tolist()

        expected = self.tok.encode(first) + [127] + self.tok.encode(second) + [127]
        self.assertEqual(read(), expected)
        self.tok.leading_space = False
        self.assertNotEqual(read(), expected)

    def test_finetune_and_generation_boundaries(self):
        prompt = "### Instruction\nin the" + RESPONSE_MARKER
        answer = " the"
        marker = DEFAULT_RESPONSE_END_MARKER
        path = self.root / "example.txt"
        path.write_text(prompt + answer)
        tok = BPE(128, lower_case=False, leading_space=True)
        tok.add_corpus(prompt + answer + marker)
        tok.train(reserve_eod=True)
        completion = tok.encode(answer) + tok.encode(marker)
        x, y = next(finetune_examples(path, tok, 128))
        self.assertEqual(x, tok.encode(prompt) + completion[:-1])
        self.assertEqual([i for i in y if i != -100], completion)
        with patch("main.generate_token_ids", return_value=iter(completion + [tok.eod_id])):
            result = generate(Mock(), tok, prompt, 128, response_end_marker=marker,
                              return_token_count=True)
        self.assertEqual(result, (prompt + answer, len(completion)))
