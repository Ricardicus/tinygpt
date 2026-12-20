"""Online GRPO for TinyGPT with binary, locally verified rewards."""
import argparse
from contextlib import nullcontext
import copy
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import torch

from bpe import BPE
from rlvr import prompt_for, read_questions, reward
from tinygpt import TinyGPT, generate_token_ids


def add_parser(commands, device, handler):
    parser = commands.add_parser("rlvr", help="Train an SFT model with GRPO and verifiable rewards.",
                                 description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name, description in (
        ("base-model", "SFT checkpoint with a response end marker"),
        ("tokenizer", "Matching tokenizer JSON"),
        ("output", "New checkpoint path"),
        ("data", "Training questions in RLVR JSONL format"),
        ("validation-data", "Held-out questions in RLVR JSONL format"),
    ):
        parser.add_argument("--" + name, type=Path, required=True, help=description)
    parser.add_argument("--log-progress", type=Path, help="CSV file, defaults to OUTPUT.progress.csv")
    parser.add_argument("--log-rollouts", type=Path, help="Append responses, rewards and advantages as JSONL")
    parser.add_argument("--device", default=device, help="PyTorch device")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle and sampling seed")
    parser.add_argument("--epochs", type=int, default=3, help="Passes over training questions")
    parser.add_argument("--batch-size", type=int, default=2, help="Questions per rollout batch")
    parser.add_argument("--group-size", type=int, default=8, help="Sampled responses per question")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Generation budget including stop tokens")
    parser.add_argument("--temperature", type=float, default=0.8, help="Positive sampling temperature")
    parser.add_argument("--lr", type=float, default=1e-6, help="AdamW learning rate")
    parser.add_argument("--policy-epochs", type=int, default=1, help="Gradient updates per mixed rollout batch")
    parser.add_argument("--clip-epsilon", type=float, default=0.2, help="GRPO probability ratio clip radius")
    parser.add_argument("--kl-beta", type=float, default=0.0, help="KL penalty. Positive values load a frozen SFT copy")
    parser.add_argument("--validation-every-steps", type=int, default=50, help="Greedy validation interval in batches, 0 for epoch end only")
    parser.add_argument("--save-every-steps", type=int, default=100, help="Checkpoint interval in batches, 0 for epoch end only")
    parser.add_argument("--no-kv-cache", dest="use_kv_cache", action="store_false", help="Disable generation KV cache")
    parser.set_defaults(command_handler=handler, command_parser=parser)


@dataclass
class Rollout:
    prompt: list
    tokens: list
    response: str
    score: float
    old_logps: torch.Tensor
    entropy: float
    advantage: float = 0.0
    reference_logps: torch.Tensor | None = None


def sample(model, tokenizer, marker, row, args, *, greedy=False):
    prompt = tokenizer.encode(prompt_for(row))
    if not prompt or len(prompt) + args.max_new_tokens > model.context_length:
        raise ValueError(f"Question {row.get('id')} needs a nonempty prompt and room for --max-new-tokens")
    tokens, logps, entropies = [], [], []

    def observe(logits, token):
        lp = logits.log_softmax(-1)
        logps.append(lp.gather(1, token).reshape(()))
        entropies.append(-(lp.exp() * lp).sum())

    for token in generate_token_ids(model, prompt, args.max_new_tokens, args.device,
                                    0 if greedy else args.temperature, 0,
                                    use_kv_cache=args.use_kv_cache,
                                    on_sample=None if greedy else observe):
        tokens.append(token)
        if token == tokenizer.eod_id or marker in tokenizer.decode(tokens):
            break
    # Keep the sampled stop IDs in the policy objective, but hide them from the verifier.
    visible = tokens[:-1] if tokens[-1] == tokenizer.eod_id else tokens
    response = tokenizer.decode(visible).partition(marker)[0]
    score = reward(row, response)
    if greedy:
        return score
    return Rollout(prompt, tokens, response, score, torch.stack(logps), torch.stack(entropies).sum().item())


def normalize(group):
    mean = sum(r.score for r in group) / len(group)
    std = math.sqrt(sum((r.score - mean) ** 2 for r in group) / len(group))
    for r in group:
        r.advantage = (r.score - mean) / std if std else 0.0
    return bool(std)


def response_logps(model, rollout, temperature):
    ids = torch.tensor([rollout.prompt + rollout.tokens], device=model.E.device)
    start = len(rollout.prompt) - 1
    logits = model(ids[:, :-1])[0, start:] / temperature
    targets = ids[0, start + 1:]
    return -torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def objective(logps, rollout, epsilon, beta):
    ratio = (logps - rollout.old_logps).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    loss = -torch.minimum(ratio * rollout.advantage, clipped * rollout.advantage)
    if beta:
        delta = rollout.reference_logps - logps
        loss = loss + beta * (delta.expm1() - delta)
    return loss.mean()


def update(model, reference, optimizer, mixed, args):
    if not mixed:
        return None, None
    if reference is not None:
        with torch.no_grad():
            for r in mixed:
                r.reference_logps = response_logps(reference, r, args.temperature)
    # Keep only one response's activation graph in memory. All ratios use the
    # original behavior policy, even when reusing the batch for multiple updates.
    for _ in range(args.policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=args.device)
        for r in mixed:
            logps = response_logps(model, r, args.temperature)
            loss = objective(logps, r, args.clip_epsilon, args.kl_beta) / len(mixed)
            loss.backward()
            total += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return total.item(), norm.item()


def load_policy(args):
    checkpoint = torch.load(args.base_model, map_location="cpu", weights_only=True)
    tokenizer = BPE()
    tokenizer.load(str(args.tokenizer))
    cfg = checkpoint.get("config")
    marker = checkpoint.get("response_end_marker")
    if not marker or not cfg or "model_state_dict" not in checkpoint:
        raise ValueError("Expected an SFT checkpoint with config and response end marker")
    if (not tokenizer.preserve_whitespace or tokenizer.vocab_size != cfg["vocab_size"]
            or checkpoint.get("eod_id") != tokenizer.eod_id
            or tokenizer.decode(tokenizer.encode(marker)) != marker):
        raise ValueError("Use the matching SFT tokenizer")
    model = TinyGPT(**cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eod_id = tokenizer.eod_id
    # Evaluation mode keeps sampling and gradient scoring deterministic given
    # the same token IDs. Autograd stays active during policy updates.
    return model.to(args.device).eval(), tokenizer, marker


def train(args, save_checkpoint, prepare_progress_log):
    if (min(args.batch_size, args.epochs, args.max_new_tokens, args.policy_epochs) < 1
            or args.group_size < 2 or min(args.validation_every_steps, args.save_every_steps) < 0):
        raise ValueError("Require positive sizes and epochs, group size >= 2 and nonnegative intervals")
    if (not 0 < args.clip_epsilon < 1 or not 0 <= args.kl_beta < math.inf
            or not 0 < args.temperature < math.inf or not 0 < args.lr < math.inf):
        raise ValueError("Require finite positive temperature and LR, 0 < clip epsilon < 1 and finite nonnegative KL beta")
    progress = args.log_progress or Path(str(args.output) + ".progress.csv")
    paths = [args.output, progress, args.base_model, args.tokenizer, args.data, args.validation_data]
    if args.log_rollouts:
        paths.append(args.log_rollouts)
    if len({path.resolve() for path in paths}) != len(paths) or args.output.exists():
        raise ValueError("Use distinct paths and a new --output checkpoint")
    training = list(read_questions(args.data))
    validation = list(read_questions(args.validation_data))
    if not training or not validation:
        raise ValueError("Training and validation both need questions")
    if set(map(prompt_for, training)).intersection(map(prompt_for, validation)):
        raise ValueError("Training and validation prompts overlap")

    model, tokenizer, marker = load_policy(args)
    reference = copy.deepcopy(model).requires_grad_(False) if args.kl_beta else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    steps = math.ceil(len(training) / args.batch_size)
    print(f"GRPO from {args.base_model} | {sum(p.numel() for p in model.parameters()):,} parameters | "
          f"context {model.context_length} | device {args.device} | LR {args.lr:g} | KL beta {args.kl_beta:g}")
    print(f"{len(training):,} questions, {steps:,} batches per epoch, {args.group_size} samples per question, "
          f"{len(validation):,} validation questions. Progress: {progress}", flush=True)

    columns = ["epoch", "step", "epoch_percent", "optimizer_steps", "loss", "grad_norm", "lr",
               "reward", "pass_at_k", "mixed_fraction", "entropy", "tokens_per_second", "validation_accuracy"]
    progress.parent.mkdir(parents=True, exist_ok=True)
    prepare_progress_log(progress, columns)
    if args.log_rollouts:
        args.log_rollouts.parent.mkdir(parents=True, exist_ok=True)
    step = updates = 0
    with progress.open("a", newline="") as output, (
        args.log_rollouts.open("a", encoding="utf-8") if args.log_rollouts else nullcontext()
    ) as log:
        writer = csv.writer(output)
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(training)
            for batch in range(1, steps + 1):
                step += 1
                offset = (batch - 1) * args.batch_size
                questions = training[offset:offset + args.batch_size]
                mixed = []
                hits = successes = tokens = 0
                entropy = 0.0
                start = time.perf_counter()
                for row in questions:
                    group = [sample(model, tokenizer, marker, row, args) for _ in range(args.group_size)]
                    if normalize(group):
                        mixed.extend(group)
                    scores = [r.score for r in group]
                    successes += sum(scores)
                    hits += any(scores)
                    tokens += sum(len(r.tokens) for r in group)
                    entropy += sum(r.entropy for r in group)
                    if log:
                        print(json.dumps({**row, "epoch": epoch, "step": step, "rewards": scores,
                                          "responses": [r.response for r in group],
                                          "advantages": [r.advantage for r in group]}), file=log, flush=True)
                speed = tokens / max(time.perf_counter() - start, 1e-9)
                loss, norm = update(model, reference, optimizer, mixed, args)
                if mixed:
                    updates += args.policy_epochs
                count = len(questions) * args.group_size
                accuracy = successes / count
                fraction = len(mixed) / count
                end = batch == steps
                val = None
                if end or (args.validation_every_steps and step % args.validation_every_steps == 0):
                    print(f"Validating {len(validation)} questions...", flush=True)
                    val = sum(sample(model, tokenizer, marker, row, args, greedy=True)
                              for row in validation) / len(validation)
                    print(f"Greedy validation accuracy: {val:.2%}", flush=True)
                writer.writerow([epoch, step, f"{100 * batch / steps:.2f}", updates, loss, norm, args.lr,
                                 accuracy, hits / len(questions), fraction, entropy / tokens, speed, val])
                output.flush()
                print(f"Epoch {epoch}/{args.epochs} | Step {step:6d} ({batch / steps:7.2%}) | Updates {updates} | "
                      f"Reward {accuracy:.3f} | Mixed {fraction:.1%} | Entropy {entropy/tokens:.3f} | "
                      f"Generation {speed:,.0f} tokens/s" + ("" if mixed else " | skipped update"), flush=True)
                if end or (args.save_every_steps and step % args.save_every_steps == 0):
                    save_checkpoint(args.output, model, optimizer, epoch if end else epoch - 1,
                                    loss if loss is not None else 0.0, updates, 0 if end else batch,
                                    response_end_marker=marker)
                    print(f"Saved {args.output}", flush=True)
    if not updates:
        print("No mixed reward groups. Weights are unchanged.", flush=True)
