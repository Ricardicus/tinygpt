"""Measure short-answer pass rates and mixed reward groups for an SFT checkpoint."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpe import BPE
from main import generate
from rlvr import prompt_for, read_questions, reward
from tinygpt import TinyGPT, MOE_DEFAULTS


def summarize(groups):
    n = len(groups)
    k = len(groups[0])
    counts = [sum(group) for group in groups]
    return (f"n={n} | pass@1 {sum(counts)/(n*k):.2%} | "
            f"pass@{k} {sum(c > 0 for c in counts)/n:.2%} | "
            f"all wrong {counts.count(0)/n:.2%} | all right {counts.count(k)/n:.2%} | "
            f"mixed {sum(0 < c < k for c in counts)/n:.2%}")


def evaluate(rows, sample, attempts, log=None):
    results = defaultdict(list)
    for i, row in enumerate(rows, 1):
        prompt = prompt_for(row)
        responses = [sample(prompt) for _ in range(attempts)]
        scores = [reward(row, response) for response in responses]
        results[row["task"]].append(scores)
        if log:
            print(json.dumps({**row, "responses": responses, "rewards": scores}), file=log, flush=True)
        if i % 10 == 0:
            print(f"Scored {i}/{len(rows)} questions", flush=True)
    for task, groups in sorted(results.items()):
        print(f"{task}: {summarize(groups)}")
    print("Overall:", summarize([group for groups in results.values() for group in groups]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("datasets/rlvr/validation.jsonl"))
    parser.add_argument("--task", action="append", help="Select a task. Repeat to combine tasks.")
    parser.add_argument("--limit", type=int, help="First N questions after task filtering")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-kv-cache", action="store_true")
    parser.add_argument("--log", type=Path, help="New JSONL file for responses and rewards")
    args = parser.parse_args()
    if args.attempts < 2 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use at least two attempts and positive question and token limits")
    if not math.isfinite(args.temperature) or args.temperature <= 0 or args.top_k < 0:
        parser.error("Use positive finite temperature and nonnegative top-k")
    rows = [r for r in read_questions(args.data) if not args.task or r["task"] in args.task]
    if not rows or set(args.task or []) - {r["task"] for r in rows}:
        parser.error("No questions matched one or more requested tasks")
    rows = rows[:args.limit]
    tokenizer = BPE()
    tokenizer.load(str(args.tokenizer))
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    marker = checkpoint.get("response_end_marker")
    if not marker or not tokenizer.preserve_whitespace:
        parser.error("Expected an SFT checkpoint with a response end marker and whitespace-preserving tokenizer")
    if (cfg["vocab_size"] != tokenizer.vocab_size or checkpoint.get("eod_id") != tokenizer.eod_id
            or tokenizer.decode(tokenizer.encode(marker)) != marker):
        parser.error("Tokenizer is incompatible with checkpoint")
    model = TinyGPT(**{key: cfg[key] for key in ("vocab_size", "context_length", "d_model", "n_heads", "num_layers")},
                    qk_norm=cfg.get("qk_norm", False),
                    **{key: cfg.get(key, value) for key, value in MOE_DEFAULTS.items()})
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.to(args.device).eval()
    torch.manual_seed(args.seed)

    def sample(prompt):
        ids = tokenizer.encode(prompt)
        if len(ids) + args.max_new_tokens > model.context_length:
            parser.error("Prompt plus generation budget exceeds the context window. Reduce --max-new-tokens.")
        text = generate(model, tokenizer, prompt, args.max_new_tokens, args.device,
                        args.temperature, args.top_k, marker, use_kv_cache=not args.no_kv_cache)
        return text[len(tokenizer.decode(ids)):]

    with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as log:
        evaluate(rows, sample, args.attempts, log)


if __name__ == "__main__":
    main()
