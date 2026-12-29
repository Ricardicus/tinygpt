"""Shared corpus discovery and bounded text streaming."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("training_data.json")


def relative_corpus_path(value):
    """Normalize a portable file path relative to the corpus root."""
    if not isinstance(value, str) or not value or "\\" in value or "\n" in value or "\r" in value:
        raise ValueError("Excluded files must be nonempty corpus-relative paths using '/' separators")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() == ".":
        raise ValueError(f"Excluded file must stay relative to the corpus root: {value}")
    return path.as_posix()


def load_config(path=None):
    config_path = Path(path or DEFAULT_CONFIG)
    with open(config_path, encoding="utf-8") as source:
        config = json.load(source)
    suffixes = config.get("suffixes")
    if not isinstance(suffixes, list) or not suffixes or any(
        not isinstance(s, str) or not s.startswith(".") or len(s) < 2
        for s in suffixes
    ):
        raise ValueError("Corpus config requires a nonempty 'suffixes' list (e.g. ['.txt']).")
    excluded = config.get("exclude_dirs", [])
    if not isinstance(excluded, list) or any(not isinstance(s, str) for s in excluded):
        raise ValueError("'exclude_dirs' must be a list of directory names.")
    exclude_files = config.get("exclude_files", [])
    manifests = config.get("exclude_files_from", [])
    if not isinstance(exclude_files, list) or not isinstance(manifests, list) or any(not isinstance(p, str) for p in manifests):
        raise ValueError("'exclude_files' and 'exclude_files_from' must be lists of paths")
    paths = {relative_corpus_path(value) for value in exclude_files}
    for manifest in manifests:
        manifest_path = Path(manifest).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = config_path.parent / manifest_path
        with manifest_path.open(encoding="utf-8") as source:
            for line in source:
                entry = line.strip()
                if entry and not entry.startswith("#"):
                    paths.add(relative_corpus_path(entry))
    result = {"suffixes": [s.lower() for s in suffixes], "exclude_dirs": excluded}
    if paths:
        result["exclude_files"] = sorted(paths)
    return result


def filter_excluded_files(folder, files, config=None):
    """Apply explicit exclusions to preselected train/validation file lists too."""
    config = config or {}
    excluded = {relative_corpus_path(value) for value in config.get("exclude_files", [])}
    if not excluded:
        return list(files)
    root = Path(folder).resolve()
    return [path for path in files if Path(path).resolve().relative_to(root).as_posix() not in excluded]


def discover_files(folder, config=None, verbose=False):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a corpus directory: {folder}")
    config = config or load_config()
    suffixes = tuple(config["suffixes"])
    excluded = set(config["exclude_dirs"])
    excluded_files = {relative_corpus_path(value) for value in config.get("exclude_files", [])}
    files = []
    skipped_files = 0
    last_report = time.monotonic()
    if verbose:
        print(f"Discovering corpus files in {folder}...", flush=True)
    def onerror(error):
        raise error
    for root, dirs, names in os.walk(folder, followlinks=False, onerror=onerror):
        dirs[:] = sorted(d for d in dirs if d not in excluded)
        for name in sorted(names):
            path = Path(root) / name
            if name.lower().endswith(suffixes) and not path.is_symlink() and path.is_file():
                if path.relative_to(folder).as_posix() not in excluded_files:
                    files.append(path)
                else:
                    skipped_files += 1
            if verbose and time.monotonic() - last_report >= 2:
                print(f"Corpus discovery: {len(files):,} accepted files found...", flush=True)
                last_report = time.monotonic()
    if not files:
        raise FileNotFoundError(f"No accepted corpus files in {folder}")
    if verbose:
        print(f"Corpus discovery complete: {len(files):,} files; {skipped_files:,} explicitly excluded.", flush=True)
    return files


def split_validation_files(files, folder, fraction, seed):
    """Deterministically hold out whole files without changing the global RNG."""
    if len(files) < 2:
        raise ValueError("Validation requires at least two corpus files; use --validation-fraction 0 to disable it.")
    root = Path(folder).resolve()
    ranked = sorted(files, key=lambda p: hashlib.sha256(
        f"{seed}:{Path(p).resolve().relative_to(root).as_posix()}".encode()
    ).digest())
    count = min(len(files) - 1, max(1, round(len(files) * fraction)))
    held_out = set(ranked[:count])
    return ([p for p in files if p not in held_out],
            [p for p in files if p in held_out])


def text_chunks(path, chunk_size=65536, max_word_chars=4096, *, leading_space=False):
    """Stream text with exact whitespace; discard oversized words (e.g. blobs).

    Only a partial word crosses read boundaries. Invalid UTF-8 is replaced.
    NUL-containing chunks are treated as binary and rejected explicitly.
    """
    if chunk_size < 1 or max_word_chars < 1:
        raise ValueError("Chunk and word limits must be positive")
    with open(path, encoding="utf-8", errors="replace", newline="") as source:
        pending = ""
        dropping = False
        carry = ""
        while True:
            block = source.read(chunk_size)
            if not block:
                break
            if "\x00" in block:
                raise ValueError(f"NUL bytes in accepted text file: {path}")
            if dropping:
                boundary = re.search(r"\s", block)
                if boundary is None:
                    continue
                block = block[boundary.start():]
                dropping = False
            text = pending + block
            boundary = list(re.finditer(r"\s+", text))
            if boundary:
                end = boundary[-1].end()
                chunk = re.sub(r"\S+", lambda m: m.group() if len(m.group()) <= max_word_chars else "", text[:end])
                # Keep the last space with the next word, even if the word
                # spans reads. Flush any trailing space at this file's EOF.
                if leading_space:
                    chunk = carry + chunk
                    carry = " " if chunk.endswith(" ") else ""
                    chunk = chunk.removesuffix(carry)
                if chunk:
                    yield chunk
                pending = text[end:]
            else:
                pending = text
            if len(pending) > max_word_chars:
                pending = ""
                dropping = True
        if carry or pending:
            yield carry + pending


def encoded_chunks(path, tokenizer, lower_case):
    """Yield a corpus file's token IDs one pretraining chunk at a time."""
    has_tokens = False
    for text in text_chunks(path, leading_space=tokenizer.leading_space):
        try:
            ids = tokenizer.encode(text.lower() if lower_case else text)
            if ids:
                has_tokens = True
                yield ids
        except ValueError as error:
            raise ValueError(f"Cannot tokenize {path}: {error}") from error
    if has_tokens and tokenizer.eod_id is not None:
        yield [tokenizer.eod_id]
