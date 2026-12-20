"""TinyGPT short-answer tasks. Keep the answer key out of the model prompt."""
import json
import re
from pathlib import Path


def prompt_for(row):
    context = f"### Context\n{row['context']}\n\n" if row["context"] else ""
    return f"{context}### Instruction\n{row['instruction']}\n\n### Response\n"


def reward(row, response):
    """Score the entire completion after the generation stop marker has been removed."""
    text = response.strip()
    answers = row["answers"]
    verifier = row["verifier"]
    # Strip sentence endings only. Keep internal punctuation and structured formats intact.
    if verifier in ("exact", "integer"):
        text = text.rstrip(".!?。！？").rstrip()
    if verifier == "exact":
        return float(any(text.casefold() == answer.rstrip(".!?。！？").casefold() for answer in answers))
    if verifier == "literal":
        return float(text in answers)
    if verifier == "integer":
        if not re.fullmatch(r"[+-]?[0-9]{1,32}", text):
            return 0.0
        return float(str(int(text)) in answers)
    if verifier == "json_array":
        try:
            values = json.loads(text)
        except (ValueError, RecursionError):
            return 0.0
        return float(isinstance(values, list) and all(type(x) is int for x in values)
                     and values == json.loads(answers[0]))
    raise ValueError(f"Unknown verifier {verifier!r}")


def read_questions(path):
    with Path(path).open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not row["answers"] or not all(reward(row, a) for a in row["answers"]):
                    raise ValueError("Answer key fails verification")
                yield row
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"{path} line {index}: {error}") from error
