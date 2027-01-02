"""Prioritize RLVR training prompts using the latest sampled response group."""
from collections import Counter
import json
import math

from rlvr import prompt_for, reward


STATES = ("unseen", "mixed", "all_right", "all_wrong")
SELECTION_COLUMNS = ["epoch", "questions", "batches", "optimizer_steps",
                     *["available_" + s for s in STATES],
                     *["selected_" + s for s in STATES],
                     *["observed_" + s for s in STATES[1:]]]


def classify(scores):
    if all(scores):
        return "all_right"
    if any(scores):
        return "mixed"
    return "all_wrong"


class QuestionSelector:
    """One sample per selected prompt per epoch, with oldest-first exploration."""

    def __init__(self, rows, *, limit=None, exploration=0.15):
        if limit is not None and limit < 1:
            raise ValueError("--questions-per-epoch must be positive")
        if not 0 < exploration <= 1:
            raise ValueError("--exploration-fraction must be in (0, 1]")
        self.rows = {prompt_for(row): row for row in rows}
        if len(self.rows) != len(rows):
            raise ValueError("Adaptive sampling requires unique training prompts")
        self.limit = limit or len(rows)
        self.exploration = exploration
        self.state = dict.fromkeys(self.rows, "unseen")
        self.last_seen = dict.fromkeys(self.rows, -1)

    def load_history(self, path):
        # IDs can be reassigned by the dataset generator. Only match the full
        # model input and re-score the saved responses with today's answer key.
        with path.open(encoding="utf-8") as source:
            for index, line in enumerate(source, 1):
                try:
                    record = json.loads(line)
                    prompt = prompt_for(record)
                    if prompt not in self.rows:
                        continue
                    responses = record["responses"]
                    if (not isinstance(responses, list) or len(responses) < 2
                            or not all(isinstance(s, str) for s in responses)):
                        raise ValueError("need at least two sampled response strings")
                    scores = [reward(self.rows[prompt], s) for s in responses]
                    self.observe(prompt, scores, 0)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path} line {index}: {exc}") from exc
        matched = len(self.rows) - list(self.state.values()).count("unseen")
        if not matched:
            raise ValueError("History contains no matching training prompts. Use a training split log.")
        return matched

    def observe(self, prompt, scores, epoch):
        self.state[prompt] = classify(scores)
        self.last_seen[prompt] = epoch

    def select(self, rng, epoch):
        prompts = list(self.rows)
        rng.shuffle(prompts)
        # Randomize ties. Unseen questions come before previously sampled ones.
        prompts.sort(key=self.last_seen.get)
        available = Counter(self.state.values())
        if self.exploration == 1:
            chosen = prompts[:self.limit]
            return [self.rows[p] for p in chosen], available, Counter(self.state[p] for p in chosen)
        mixed = [p for p in prompts if self.state[p] == "mixed"]
        explore = [p for p in prompts if self.state[p] != "mixed"]
        unseen = available["unseen"]
        rechecks = math.ceil((len(explore) - unseen) * self.exploration)
        budget = min(self.limit, len(mixed) + unseen + rechecks)
        # When capped, reserve room for exploration even if mixed prompts
        # alone fill the budget. A single slot alternates over multiple epochs.
        reserve = math.ceil(budget * self.exploration)
        if budget == 1 and mixed:
            reserve = int(math.floor(epoch * self.exploration) > math.floor((epoch - 1) * self.exploration))
        if budget > 1 and mixed:
            reserve = min(reserve, budget - 1)
        explore_count = min(unseen + rechecks, max(reserve, budget - len(mixed)))
        chosen = mixed[:budget - explore_count] + explore[:explore_count]
        rng.shuffle(chosen)
        selected = Counter(self.state[p] for p in chosen)
        return [self.rows[p] for p in chosen], available, selected
