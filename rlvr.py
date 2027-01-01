"""TinyGPT short-answer tasks. Keep the answer key out of the model prompt."""
import json
import re
import unicodedata
from pathlib import Path


def prompt_for(row):
    context = f"### Context\n{row['context']}\n\n" if row["context"] else ""
    return f"{context}### Instruction\n{row['instruction']}\n\n### Response\n"


def _normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    text = text.translate(str.maketrans({"’": "'", "“": '"', "”": '"'}))
    return " ".join(text.split()).rstrip(".!。！")


def _responses(part):
    # Templates come from the question generator. Only the exact subject
    # and answer are allowed. No free text before or after a matched claim.
    for answer in part["answers"]:
        for form in ("{}", "It is {}", "It's {}", "The answer is {}", *part["forms"]):
            yield _normalize(form.replace("{}", answer))


def _pair_matches(parts, text):
    first, second = parts
    left, right = set(_responses(first)), set(_responses(second))
    # Try every boundary because names can themselves contain commas, periods
    # or "and". Require complete answers on both sides, in the requested order.
    numbered = re.match(r"^1[.)]\s+", text)
    if numbered:
        text = text[numbered.end():]
        separator = r"\s+2[.)]\s+"
    else:
        separator = r"[,;]\s*(?:and\s+)?|[.!]\s+|\s+and\s+|\n+"
    for match in re.finditer(separator, text, flags=re.IGNORECASE):
        if (_normalize(text[:match.start()]) in left
                and _normalize(text[match.end():]) in right):
            return True
    return False


def reward(row, response):
    """Score the entire completion after the generation stop marker has been removed."""
    text = response.strip()
    answers = row["answers"]
    verifier = row["verifier"]
    if verifier == "sentence":
        return float(_normalize(text) in _responses(row))
    if verifier == "pair":
        return float(_pair_matches(row["parts"], text))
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
