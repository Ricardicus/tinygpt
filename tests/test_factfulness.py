"""Compare factual recall in plain completions and single-turn TinyGPT chat."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import re
import sys
import unicodedata

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bpe import BPE
from chat_app.server import format_prompt
from main import default_device, generate
from rlvr import read_questions
from tinygpt import TinyGPT

if __package__:
    from .factfulness_data import Case, expanded_cases
else:
    from factfulness_data import Case, expanded_cases


def str2bool(value):
    if value.lower() in ("yes", "true", "t", "1", "y"):
        return True
    if value.lower() in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected")


# Preserve the original prompts, answer keys and substring scoring for historical runs.
tests = [
    {
        "name": "Country -> Capitals",
        "basePrompt": "The capital of ",
        "variations": [
            "Norway",
            "Sweden",
            "Denmark",
            "Finland",
            "Germany",
            "France",
            "Spain",
            "Italy",
            "Portugal",
            "the Netherlands",
            "Belgium",
            "Austria",
            "Poland",
            "the Czech Republic",
            "Hungary",
            "Ireland",
            "the United Kingdom",
            "Greece",
            "Canada",
            "Japan",
            "Australia"
        ],
        "responses": [
            "Oslo",
            "Stockholm",
            "Copenhagen",
            "Helsinki",
            "Berlin",
            "Paris",
            "Madrid",
            "Rome",
            "Lisbon",
            "Amsterdam",
            "Brussels",
            "Vienna",
            "Warsaw",
            "Prague",
            "Budapest",
            "Dublin",
            "London",
            "Athens",
            "Ottawa",
            "Tokyo",
            "Canberra"
        ]
    },
    {
        "name": "Capital -> Countries",
        "basePrompt": "",
        "variations": [
            "Oslo is the capital of ",
            "Stockholm is the capital of ",
            "Copenhagen is the capital of ",
            "Helsinki is the capital of ",
            "Berlin is the capital of ",
            "Paris is the capital of ",
            "Madrid is the capital of ",
            "Rome is the capital of ",
            "Lisbon is the capital of ",
            "Amsterdam is the capital of "
        ],
        "responses": [
            "Norway",
            "Sweden",
            "Denmark",
            "Finland",
            "Germany",
            "France",
            "Spain",
            "Italy",
            "Portugal",
            "Netherlands"
        ]
    },
    {
        "name": "Opposites",
        "basePrompt": "The opposite of ",
        "variations": [
            "hot, is",
            "up, is",
            "big, is",
            "happy, is",
            "fast, is",
            "light, is",
            "young, is",
            "rich, is"
        ],
        "responses": [
            ["cold", "cool"],
            "down",
            "small",
            ["sad", "unhappiness", "not happy", "unhappy", "misery"],
            "slow",
            "dark",
            "old",
            "poor"
        ]
    }
]


def legacy_cases():
    for group in tests:
        for variation, expected in zip(group["variations"], group["responses"]):
            prompt = group["basePrompt"] + variation
            answers = tuple(expected) if isinstance(expected, list) else (expected,)
            yield Case(group["name"], prompt, "", answers)


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    return " ".join(text.strip().strip('“”"').split())


def mentions(case, response):
    text = normalize(response)
    return any(re.search(r"(?<!\w)" + re.escape(normalize(a)) + r"(?!\w)", text) for a in case.answers)


def correct(case, response):
    """Match a bare answer or a complete known assertion at the start of the response."""
    text = normalize(response.strip().split("\n\n")[0])
    for answer in case.answers:
        for form in ("{}", "It is {}", "The answer is {}", *case.forms):
            expected = normalize(form.format(answer)).rstrip(".")
            if text.startswith(expected):
                tail = text[len(expected):]
                if not tail or re.match(r"[.!?]+(?:\s|$)", tail):
                    return True
    return False


def select_cases(args):
    if args.suite == "legacy":
        return list(legacy_cases())[:args.limit]
    excluded = set()
    if args.exclude_rlvr:
        excluded = {row["instruction"] for row in read_questions(args.exclude_rlvr)}
    groups = {}
    for case in expanded_cases(tests[-1], excluded):
        groups.setdefault(case.category, []).append(case)
    if args.category:
        unknown = set(args.category) - groups.keys()
        if unknown:
            raise ValueError(f"Unknown or empty categories {sorted(unknown)}. Available: {', '.join(groups)}")
        groups = {name: groups[name] for name in dict.fromkeys(args.category)}
    rng = random.Random(args.seed)
    for cases in groups.values():
        rng.shuffle(cases)
    # A short run should cover multiple topics. Use the same cases for both modes.
    selected = []
    while any(groups.values()):
        selected.extend(cases.pop() for cases in groups.values() if cases)
    return selected[:args.limit]


def evaluate(model, tokenizer, marker, cases, mode, args, log):
    torch.manual_seed(args.seed)
    totals, passed, mentioned = Counter(), Counter(), Counter()
    legacy = args.suite == "legacy"
    print(f"Running {args.suite} / {mode} on {len(cases)} questions", flush=True)
    for index, case in enumerate(cases, 1):
        prompt = case.completion if mode == "completion" else format_prompt([("user", case.question)])
        result = generate(model, tokenizer, prompt, args.max_new_tokens, args.device,
                          temperature=args.temperature, top_k=0, use_kv_cache=args.use_kv_cache,
                          response_end_marker=marker if mode == "chat" else None)
        if legacy:
            if not tokenizer.preserve_whitespace:
                result = result.replace(tokenizer.get_end_of_word_mark(), " ")
            response = result.split(".")[0] + "."
            success = any(a.lower() in response.lower() for a in case.answers)
        else:
            prefix = tokenizer.decode(tokenizer.encode(prompt))
            if not result.startswith(prefix):
                raise ValueError("Decoded prompt differs from the start of the generation")
            response = result[len(prefix):]
            if not tokenizer.preserve_whitespace:
                response = response.replace(tokenizer.get_end_of_word_mark(), " ")
            success = correct(case, response)
        found = mentions(case, response)
        mentioned[case.category] += int(found)
        totals[case.category] += 1
        passed[case.category] += int(success)
        if args.verbose or not success:
            print(f"{'PASS' if success else 'FAIL'} [{case.category}] {prompt!r} "
                  f"expected {case.answers!r}, got {response!r}")
        if log:
            print(json.dumps(dict(suite=args.suite, mode=mode, category=case.category, prompt=prompt,
                                  answers=case.answers, response=response, correct=success, mentioned=found),
                             ensure_ascii=False), file=log, flush=True)
        if index % 25 == 0:
            print(f"{mode} {index}/{len(cases)} | {sum(passed.values())/index:.2%}", flush=True)

    print(f"\nTEST SUMMARY ({args.suite} / {mode})")
    for category, n in totals.items():
        extra = "" if legacy else f"  |  Mentioned {mentioned[category]}/{n}"
        print(f"{category:20} : {passed[category]:3}/{n:<3} ({passed[category]/n:7.2%}){extra}")
    count = sum(passed.values())
    print(f"Total Tests : {len(cases)}\nPassed      : {count}\nFailed      : {len(cases)-count}"
          f"\nAccuracy    : {count/len(cases):.2%}", flush=True)
    if not legacy:
        print(f"Answer mentioned anywhere: {sum(mentioned.values())}/{len(cases)} (diagnostic only)")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--suite", choices=["expanded", "legacy"], default="expanded",
                        help="Default expanded, or legacy for the original 39 completion tests")
    parser.add_argument("--mode", choices=["completion", "chat", "both"], default="completion")
    parser.add_argument("--category", action="append", help="Repeat to select topics. See details.md for names.")
    parser.add_argument("--exclude-rlvr", type=Path, help="Exclude facts from this RLVR JSONL, including reverse questions")
    parser.add_argument("--limit", type=int, help="Maximum questions per mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--log", type=Path, help="New JSONL file for individual prompts, answers and outcomes")
    parser.add_argument("--verbose", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--no-kv-cache", dest="use_kv_cache", action="store_false")
    # Accepted for compatibility. Saved tokenizers already contain their settings.
    parser.add_argument("--lower-case", type=str2bool, help=argparse.SUPPRESS)
    parser.add_argument("--bpe-part", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.suite == "legacy" and (args.mode != "completion" or args.exclude_rlvr or args.category):
        parser.error("Legacy uses the original completion prompts without topic or RLVR filters")
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Question and token limits must be positive")
    if args.temperature < 0 or not math.isfinite(args.temperature):
        parser.error("Temperature must be finite and nonnegative")
    try:
        cases = select_cases(args)
        if args.log and args.log.exists():
            parser.error(f"Choose a new log path. {args.log} already exists")
        tokenizer = BPE()
        tokenizer.load(str(args.tokenizer))
        checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        marker = checkpoint.get("response_end_marker")
        if cfg["vocab_size"] != tokenizer.vocab_size or checkpoint.get("eod_id") != tokenizer.eod_id:
            parser.error("Use the tokenizer matching the checkpoint")
        model = TinyGPT(**cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        del checkpoint
        model.to(args.device).eval()
        modes = ["completion", "chat"] if args.mode == "both" else [args.mode]
        if "chat" in modes and not marker:
            print("No SFT response end marker. Testing chat prompts on a base checkpoint.")
        with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as log:
            for mode in modes:
                evaluate(model, tokenizer, marker, cases, mode, args, log)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
