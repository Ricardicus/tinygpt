import json
import time
import os
import re
import heapq
from collections import Counter, OrderedDict
from datetime import timedelta, datetime
from corpus import text_chunks


EOD_TOKEN = "<|endoftext|>"


class BPE:
    def __init__(
        self,
        vocab_size=1000,
        verbose=False,
        model_file="bpe_model.json",
        lower_case=True,
        end_of_word_mark="</w>",
        max_unique_words=100_000,
        max_word_chars=4096,
        leading_space=False,
    ):
        if max_unique_words < 1 or max_word_chars < 1:
            raise ValueError("BPE word limits must be positive")
        self.max_unique_words = max_unique_words
        self.max_word_chars = max_word_chars
        self.preserve_whitespace = True
        self.leading_space = leading_space
        self.alphabet = set(" \t\r\n")
        self.character_freq = Counter()
        self.unknown_token = None
        self.eod_id = None
        self.skipped_words = 0
        self.vocab_size = vocab_size
        self._encoding_state = None
        self._word_cache = OrderedDict()
        self._merge_ranks = {}
        self.merges = {}  # Dict of (a, b) => freq_at_merge
        self.vocab = {}  # Token -> ID mapping
        self.rev_vocab = {}  # ID -> Token mapping
        self.word_freq = {}  # {tuple_of_symbols: count} — memory-efficient
        self.verbose = verbose
        self.model_file = model_file  # default save/load path
        self.lower_case = lower_case
        self.end_of_word_mark = end_of_word_mark

    def _pieces(self, text):
        # Try a space-prefixed word first. Consume other whitespace one
        # character at a time so the last space in a run can join the word.
        pattern = r" ?\S+|\s" if self.leading_space else r"\S+|\s+"
        for match in re.finditer(pattern, text):
            yield match.group()

    def add_corpus(self, text: str):
        """Add raw text data to the training corpus (frequency-counted)."""
        if self.lower_case:
            text = text.lower()
        self.observe_characters(text)
        for word in self._pieces(text):
            if word.isspace():
                continue
            self.alphabet.update(word)
            if len(word) > self.max_word_chars:
                self.skipped_words += 1
                continue
            key = tuple(word)
            if not self.preserve_whitespace:
                key += (self.end_of_word_mark,)
            if key not in self.word_freq and len(self.word_freq) >= self.max_unique_words:
                self.skipped_words += 1
                continue
            self.word_freq[key] = self.word_freq.get(key, 0) + 1

    def observe_characters(self, text):
        """Count characters across all scanned text, beyond the word sample."""
        if self.lower_case:
            text = text.lower()
        self.character_freq.update(text)
        self.alphabet.update(text)

    def restrict_alphabet(self, max_symbols, keep_chars=""):
        """Keep frequent characters and map excluded characters to one token."""
        required = set(" \t\r\n'\"<->?!:")
        required.update(keep_chars)
        if max_symbols < len(required) + 1:
            raise ValueError(f"Alphabet cap must allow at least {len(required) + 1} base tokens for required characters and <unk>")
        # Preserve ordinary printable ASCII when the cap has enough room.
        ascii_chars = {chr(code) for code in range(32, 127)} | set("\t\r\n")
        if max_symbols >= len(required | ascii_chars) + 1:
            required |= ascii_chars
        candidates = sorted(self.base_alphabet() - required,
                            key=lambda char: (-self.character_freq[char], char))
        allowed = required | set(candidates[:max_symbols - len(required) - 1])
        self.unknown_token = "<unk>"
        self.alphabet = allowed | {self.unknown_token}
        remapped = {}
        for word, frequency in self.word_freq.items():
            symbols = tuple(char if char in allowed else self.unknown_token for char in word)
            remapped[symbols] = remapped.get(symbols, 0) + frequency
        self.word_freq = remapped

    def get_end_of_word_mark(self):
        return self.end_of_word_mark

    def get_stats(self):
        """Count frequency of symbol pairs, weighted by word frequency."""
        pairs = Counter()
        for word, freq in self.word_freq.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs

    def merge_vocab(self, pair):
        """Merge a given pair everywhere in the data (frequency-aware)."""
        new_symbol = pair[0] + pair[1]
        new_word_freq = {}
        for word, freq in self.word_freq.items():
            merged = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                    merged.append(new_symbol)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            key = tuple(merged)
            new_word_freq[key] = new_word_freq.get(key, 0) + freq
        self.word_freq = new_word_freq
        return new_symbol

    def base_alphabet(self):
        """Characters/symbols required before learning any merges."""
        return self.alphabet | {ch for word in self.word_freq for ch in word} | set("'\"<->?!:")

    def add_eod(self):
        """Extend a tokenizer without renumbering any existing IDs."""
        if EOD_TOKEN in self.vocab or self.vocab_size in self.rev_vocab:
            raise ValueError("End-of-document token or ID already in use")
        self.eod_id = self.vocab_size
        self.vocab[EOD_TOKEN] = self.eod_id
        self.rev_vocab[self.eod_id] = EOD_TOKEN
        self.vocab_size += 1

    def train(self, batch_merges: int = 4, *, reserve_eod=False):
        """
        Learn BPE merges until vocab size is reached or no more merges.

        Trains faster by merging multiple (batch_merges) pairs per iteration
        instead of only the single best one.
        """

        self._encoding_state = None
        if batch_merges < 1:
            raise ValueError("batch_merges must be positive")
        target = self.vocab_size - int(reserve_eod)
        self.eod_id = None
        vocab = self.base_alphabet()
        if len(vocab) >= target:
            raise ValueError(
                f"BPE base alphabet requires {len(vocab):,} tokens, but vocab_size "
                f"is {target:,}; increase vocab_size to leave room for merges."
            )
        iteration = 0

        while len(vocab) < target:
            start_time = time.time()

            # Count all pair frequencies once
            pairs = self.get_stats()
            if reserve_eod:
                # Literal marker text in documents must remain ordinary text.
                for i in range(1, len(EOD_TOKEN)):
                    pairs.pop((EOD_TOKEN[:i], EOD_TOKEN[i:]), None)
            if not pairs:
                break

            # Select top-k pairs to merge this round
            top_k = heapq.nlargest(batch_merges, pairs.items(), key=lambda x: x[1])
            del pairs

            # Merge them sequentially in descending frequency order
            for (a, b), freq in top_k:
                new_symbol = self.merge_vocab((a, b))
                self.merges[(a, b)] = freq
                vocab.add(new_symbol)
                if len(vocab) >= target:
                    break  # stop early if we reached target vocab size

            iteration += 1

            # --- progress output ---
            if self.verbose:
                elapsed = time.time() - start_time
                pct = int(len(vocab) / max(target, 1) * 100)
                print(
                    f"\rBPE training... {pct}% "
                    f"(iteration {iteration}, merged {len(self.merges)} pairs, "
                    f"batch size={batch_merges}, time={elapsed:.2f}s)",
                    end="",
                )

            # stop if we reached vocab target
            if len(vocab) >= target:
                break

        # ---- Build vocab dicts ----
        self.vocab = {tok: i for i, tok in enumerate(sorted(vocab))}
        self.rev_vocab = {i: tok for tok, i in self.vocab.items()}
        if reserve_eod:
            self.vocab_size = target
            self.add_eod()

        if self.verbose:
            print(
                f"\nBPE training complete: {len(self.vocab)} tokens, {len(self.merges)} merges."
            )
        self.word_freq.clear()
        if self.verbose and self.skipped_words:
            print(f"BPE sampling limits skipped {self.skipped_words:,} words.")
        return len(vocab) == target

    def encode_word(self, word):
        """Encode a single word using learned merges."""
        # Start with characters + end-of-word marker
        if self.lower_case:
            word = word.lower()
        state = (id(self.merges), id(self.vocab), self.preserve_whitespace,
                 self.lower_case, self.end_of_word_mark, self.unknown_token)
        if state != self._encoding_state:
            self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
            self._word_cache.clear()
            self._encoding_state = state
        cached = self._word_cache.get(word)
        if cached is not None:
            self._word_cache.move_to_end(word)
            return list(cached)

        symbols = [char if char in self.vocab or self.unknown_token is None else self.unknown_token
                   for char in word]
        if not self.preserve_whitespace:
            symbols.append(self.end_of_word_mark)

        # Only inspect pairs that actually occur in this word. Advance through
        # merge ranks monotonically to preserve the original one-pass semantics,
        # including tokenizers trained with batches of merges.
        last_rank = -1
        while len(symbols) > 1:
            best_rank = len(self._merge_ranks)
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and last_rank < rank < best_rank:
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged = []
            i = 0
            while i < len(symbols):
                if (i + 1 < len(symbols)
                        and (symbols[i], symbols[i + 1]) == best_pair):
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
            last_rank = best_rank

        try:
            ids = tuple(self.vocab[s] for s in symbols)
        except KeyError as e:
            raise ValueError(f"Unknown symbol during encoding: {e.args[0]}") from e
        # Bound both cache entries and per-entry word size.
        if len(word) <= 256:
            self._word_cache[word] = ids
            if len(self._word_cache) > 32768:
                self._word_cache.popitem(last=False)
        return list(ids)

    def encode(self, text: str):
        """Encode text into token IDs."""
        ids = []
        if self.lower_case:
            text = text.lower()
        if not self.preserve_whitespace:
            for word in text.strip().split():
                ids.extend(self.encode_word(word))
            return ids
        for piece in self._pieces(text):
            if piece.isspace():
                for char in piece:
                    if char not in self.vocab:
                        if self.unknown_token is None:
                            raise ValueError(f"Unknown whitespace during encoding: {char!r}")
                        ids.append(self.vocab[self.unknown_token])
                    else:
                        ids.append(self.vocab[char])
            else:
                ids.extend(self.encode_word(piece))
        return ids

    def decode(self, ids):
        """Decode token IDs back into text."""
        text = "".join(self.rev_vocab[i] for i in ids)
        return text if self.preserve_whitespace else text.rstrip()

    def print_merges_info(self, top_k: int = 10):
        """Print the top-K merges by frequency at merge time."""
        if not self.merges:
            print("No merges learned.")
            return

        # Sort by frequency (descending) and take top_k
        top = sorted(self.merges.items(), key=lambda x: x[1], reverse=True)[:top_k]

        print(f"Total merges learned: {len(self.merges)}")
        print(f"Top {len(top)} merges by frequency at merge time:")
        for i, ((a, b), freq) in enumerate(top, 1):
            print(f"{i:3d}: ({a}, {b}) -> {a+b}, frequency: {freq}")

    # ---------- Persistence ----------
    def save(self, path: str = None):
        """Save the BPE model to a JSON file."""
        out_path = path or self.model_file
        with open(out_path, "w", encoding="utf-8") as f:
            self.write_json(f)
        if self.verbose:
            print(f"Saved BPE model to {out_path}")

    def write_json(self, output):
        data = {
            "vocab_size": self.vocab_size,
            "lower_case": self.lower_case,
            "preserve_whitespace": self.preserve_whitespace,
            "leading_space": self.leading_space,
            "unknown_token": self.unknown_token,
            "vocab": self.vocab,
            "end-of-word-mark": self.end_of_word_mark,
            # save merges as list of [a, b, freq] for portability
            "merges": [[a, b, freq] for (a, b), freq in self.merges.items()],
        }
        if self.eod_id is not None:
            data["eod_id"] = self.eod_id
        json.dump(data, output, indent=2)

    def load(self, path: str = None):
        """
        Load tokenizer state from JSON (created by save()).
        Rebuilds vocab, rev_vocab, and merges; does NOT load training data.
        """
        in_path = path or self.model_file
        with open(in_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        # Missing flag denotes a legacy tokenizer; keep its token IDs/behavior.
        self._encoding_state = None
        self.preserve_whitespace = payload.get("preserve_whitespace", False)
        self.leading_space = payload.get("leading_space", False)
        self.unknown_token = payload.get("unknown_token")
        self.lower_case = payload.get("lower_case", self.lower_case)
        self.vocab_size = int(payload.get("vocab_size", self.vocab_size))
        self.end_of_word_mark = payload.get("end-of-word-mark", "</w>")

        # rebuild merges as a dict { (a,b): freq }
        raw_merges = payload.get("merges", [])
        self.merges = {(a, b): int(freq) for a, b, freq in raw_merges}

        # vocab: token -> id
        self.vocab = {str(k): int(v) for k, v in payload.get("vocab", {}).items()}
        self.rev_vocab = {v: k for k, v in self.vocab.items()}
        if self.unknown_token is not None and self.unknown_token not in self.vocab:
            raise ValueError("Tokenizer fallback token is missing from its vocabulary")

        self.eod_id = payload.get("eod_id")
        if self.eod_id is not None and (
            type(self.eod_id) is not int or not 0 <= self.eod_id < self.vocab_size
            or self.vocab.get(EOD_TOKEN) != self.eod_id
            or len(self.rev_vocab) != len(self.vocab)
            or any(a + b == EOD_TOKEN for a, b in self.merges)
        ):
            raise ValueError("Invalid end-of-document token in tokenizer")

        # training data intentionally left empty
        self.word_freq = {}

        if self.verbose:
            print(f"Loaded BPE model from {in_path}")

def getBPE(
    data,
    vocab_size=1920,
    verbose=True,
    tokenizer_path=None,
    bpe_part=0.01,
    lower_case=True,
    bpe_max_words=100_000,
    character_sources=(),
    bpe_alphabet_policy="limit",
    bpe_max_chars=0,
    bpe_keep_chars="",
    bpe_leading_space=False,
):
    """Load existing tokenizer or train a new one."""
    if tokenizer_path and os.path.exists(tokenizer_path):
        bpe = BPE(
            vocab_size=vocab_size,
            verbose=verbose,
            model_file=tokenizer_path,
            lower_case=lower_case,
        )
        bpe.load()
        if bpe_leading_space and not bpe.leading_space:
            raise ValueError("--bpe-leading-space requires a fresh tokenizer path or an existing leading-space tokenizer")
        if bpe_keep_chars:
            print('Using an existing tokenizer; --bpe-keep-chars cannot change its vocabulary.', flush=True)
        if verbose:
            print(f"Using existing tokenizer from '{tokenizer_path}'")
        return bpe

    if bpe_alphabet_policy not in ("limit", "expand", "error"):
        raise ValueError("BPE alphabet policy must be limit, expand or error")
    if bpe_max_chars < 0 or (bpe_max_chars and bpe_alphabet_policy != "limit"):
        raise ValueError("--bpe-max-chars must be nonnegative and requires alphabet policy limit")
    if bpe_max_chars >= vocab_size:
        raise ValueError("--bpe-max-chars must be smaller than --vocab_size to leave room for merges")
    if bpe_max_chars and bpe_max_chars < len(set(" \t\r\n'\"<->?!:")) + 1:
        raise ValueError("--bpe-max-chars must be at least 13 for reserved symbols and <unk>")
    bpe = BPE(
        vocab_size=vocab_size,
        verbose=verbose,
        model_file=(tokenizer_path or "bpe_model.json"),
        leading_space=bpe_leading_space,
        lower_case=lower_case,
    )
    keep_chars = bpe_keep_chars.lower() if lower_case else bpe_keep_chars
    bpe.alphabet.update(keep_chars)
    if bpe_max_chars and len(set(" \t\r\n'\"<->?!:") | set(keep_chars)) + 1 > bpe_max_chars:
        raise ValueError('--bpe-max-chars is too small for required characters and <unk>')
    if verbose:
        if tokenizer_path:
            print(
                f"Creating new tokenizer; will save to '{tokenizer_path}' after training"
            )
        else:
            print(
                "Creating new tokenizer (no model path specified; using default inside BPE)"
            )

    if not 0 < bpe_part <= 1:
        raise ValueError("--bpe-part must be greater than 0 and at most 1")
    bpe.max_unique_words = bpe_max_words
    if bpe_max_words < 1:
        raise ValueError("--bpe-max-words must be positive")
    total = len(data)
    if verbose:
        print("Feeding data to BPE...", flush=True)
    last_report = time.monotonic()
    import math
    sample_count = max(1, math.ceil(total * bpe_part))
    # Learn merges from the word sample; rank characters using the full corpus.
    for i, row in enumerate(data):
        if i < sample_count:
            bpe.add_corpus(row)
        else:
            bpe.observe_characters(row)
        if verbose and time.monotonic() - last_report >= 2:
            print(f"BPE input: {i + 1:,} / {total:,} chunks processed", flush=True)
            last_report = time.monotonic()
    # Include held-out character counts without learning word merges from them.
    if verbose and character_sources:
        print("Scanning validation character coverage...", flush=True)
    for path in character_sources:
        for row in text_chunks(path):
            bpe.observe_characters(row)
            if verbose and time.monotonic() - last_report >= 2:
                print(f"Validation character coverage: {path}", flush=True)
                last_report = time.monotonic()
    base_size = len(bpe.base_alphabet())
    if bpe_alphabet_policy == "limit" and (base_size >= bpe.vocab_size - 1 or
                                          (bpe_max_chars and base_size > bpe_max_chars)):
        cap = bpe_max_chars or max(len(set(" \t\r\n'\"<->?!:")) + 1, bpe.vocab_size // 2)
        if cap >= bpe.vocab_size - 1:
            raise ValueError("Vocabulary is too small to hold reserved symbols plus merges")
        bpe.restrict_alphabet(cap, keep_chars=keep_chars)
        print(f"Limiting BPE base alphabet from {base_size:,} to {len(bpe.base_alphabet()):,} tokens. "
              f"Less frequent characters map to <unk>; vocabulary stays at {bpe.vocab_size:,}.", flush=True)
    elif bpe_alphabet_policy == "expand" and base_size >= bpe.vocab_size - 1:
        requested = bpe.vocab_size
        # Retain all observed Unicode characters and leave room for useful merges.
        required = base_size + max(2048, requested // 2)
        bpe.vocab_size = 1 << (required - 1).bit_length()
        print(f"BPE base alphabet needs {base_size:,} tokens. Expanding vocabulary "
              f"from {requested:,} to {bpe.vocab_size:,} to leave room for merges. "
              "The model will use the expanded vocabulary.", flush=True)
    if verbose:
        print(f"Training BPE merges on {sample_count}/{total} chunks "
              f"(base alphabet: {len(bpe.base_alphabet()):,}, vocabulary target: {bpe.vocab_size:,}).", flush=True)
    bpe.train(reserve_eod=True)

    if tokenizer_path:
        bpe.save(tokenizer_path)
        if verbose:
            print(f"Saved new tokenizer to '{tokenizer_path}'")

    if verbose:
        print("BPE ready.")
    return bpe


