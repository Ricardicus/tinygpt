"""Schedule pretraining files by their first eligible optimizer update."""
import json
import math
from pathlib import Path

import numpy as np


def load_curriculum(path, folder, files):
    """Group files in release order, matching exact relative file or directory paths."""
    stages = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(stages, list) or not stages:
        raise ValueError("Curriculum must be a nonempty JSON list of stages")
    selectors = {}
    previous = {}
    groups = [[] for _ in stages]
    for index, stage in enumerate(stages):
        if not isinstance(stage, dict) or set(stage) != {"at", "add"}:
            raise ValueError("Each curriculum stage requires 'at' and 'add'")
        unit, value = parse_start(stage["at"])
        if index == 0 and value != 0:
            raise ValueError("Curriculum must start at zero")
        if index and value <= previous.get(unit, 0):
            raise ValueError("Curriculum starts must increase")
        previous[unit] = value
        if not isinstance(stage["add"], list) or not stage["add"]:
            raise ValueError("Curriculum 'add' must be a nonempty list")
        for name in stage["add"]:
            if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Expected a corpus-relative path, got {name!r}")
            key = Path(name).parts
            if not key or key in selectors:
                raise ValueError(f"Invalid or duplicate curriculum path: {name}")
            selectors[key] = index

    root = Path(folder)
    matched = set()
    for file in files:
        relative = Path(file).relative_to(root)
        parts = relative.parts
        for depth in range(len(parts), 0, -1):
            key = parts[:depth]
            if key in selectors:
                groups[selectors[key]].append(file)
                matched.add(key)
                break
        else:
            raise ValueError(f"No curriculum stage covers {relative}")
    for key in selectors.keys() - matched:
        raise ValueError(f"No training files matched curriculum path {Path(*key)}")
    return stages, groups


def parse_start(at):
    if type(at) is int and at >= 0:
        return "step", at
    if isinstance(at, str) and at.endswith("%"):
        percent = float(at[:-1])
        if 0 <= percent < 100:
            return "percent", percent
    raise ValueError(f"Expected a nonnegative step or a percentage below 100%, got {at!r}")


def plan_curriculum(stages, token_ends, width, batch_size):
    # A window straddling a boundary belongs to the later stage.
    limits = [end // width for end in token_ends]
    steps = (limits[-1] + batch_size - 1) // batch_size
    starts = []
    for stage in stages:
        unit, value = parse_start(stage["at"])
        starts.append(math.floor(steps * value / 100) if unit == "percent" else value)
    if starts[0] != 0 or starts[-1] >= steps or any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError(f"Curriculum starts must increase from 0 to below {steps} steps: {starts}")
    for i, (start, limit) in enumerate(zip(starts, limits)):
        if i and start * batch_size > limits[i - 1]:
            raise ValueError(f"Curriculum stage {i + 1} starts too late at {start:,}. "
                             f"Move it to step {limits[i - 1] // batch_size:,} or earlier "
                             "to avoid repeating earlier windows.")
        if limit <= (limits[i - 1] if i else 0):
            raise ValueError(f"Curriculum stage {i + 1} adds no complete training windows")
        print(f"Curriculum after {start:,} updates: add {', '.join(stages[i]['add'])} "
              f"({limit:,} total eligible windows)", flush=True)
    return list(zip(starts, limits))


def curriculum_batches(reader, plan, batch_size, epoch, resume_step):
    """Replay the same permutation on resume without reading skipped batches."""
    windows = reader.windows()
    order = np.arange(len(windows), dtype=np.int64)
    rng = np.random.default_rng(epoch)
    if epoch:
        plan = [(0, len(windows))]
    for i, (step, limit) in enumerate(plan):
        start = step * batch_size
        # The consumed prefix stays fixed. Mix newly eligible and remaining windows.
        rng.shuffle(order[start:limit])
        stop = plan[i + 1][0] * batch_size if i + 1 < len(plan) else len(order)
        start = max(start, resume_step * batch_size)
        if start >= stop:
            continue
        print(f"Epoch {epoch + 1} step {start // batch_size + 1:,}: "
              f"curriculum stage {i + 1 if not epoch else 'all'}, {limit:,} eligible windows", flush=True)
        for offset in range(start, stop, batch_size):
            yield windows[order[offset:offset + batch_size]]
