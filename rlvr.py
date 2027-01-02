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


# Expand only known claims, including forms in previously generated JSONL files.
# These patterns also apply to each half of a paired question.
_CLAIMS = (
    ('{} wrote @', ('{} wrote the book @', 'The author of @ is {}',
                    'The author of the book @ is {}', 'The book @ was written by {}',
                    '{} is the author of @', '@ is written by {}')),
    ('{} painted @', ('The painting @ was painted by {}', 'The artist behind @ is {}',
                      '{} is the artist who painted @')),
    ('{} directed @', ('{} directed the film @', 'The director of @ is {}',
                       'The film @ was directed by {}')),
    ('{} developed @', ('The developer of @ is {}', 'The developer of @ was {}')),
    ('{} designed @', ('The designer of @ is {}', '@ was designed by {}')),
    ('@ is located in {}', ('@ is a city in {}', 'The city of @ is located in {}',
                            '@ is situated in {}')),
    ('The capital of @ is {}', ("@'s capital city is {}", 'The capital of @ is the city of {}',
                                '{} serves as the capital of @')),
    ('The atomic number of @ is {}', ("@'s atomic number is {}", '@ has an atomic number of {}')),
    ('@ won the Nobel Prize in {}', ('@ was awarded the Nobel Prize in {}',)),
    ('@ is in the constellation {}', ('The star @ is in the constellation {}',)),
    ('@ is the symbol for {}', ('The chemical symbol @ stands for {}',)),
    ('@ has atomic number {}', ('The element @ has atomic number {}',)),
    ('The @ took place in {}', ('The @ was in {}',)),
)

_PAST = {
    "capture": "captured", "seal": "sealed", "begin": "began", "conquer": "conquered",
    "reach": "reached", "write": "wrote", "sail": "sailed", "occur": "occurred",
    "create": "created", "purchase": "purchased", "declare": "declared", "invade": "invaded",
    "take": "took", "ascend": "ascended", "publish": "published", "open": "opened",
    "federate": "federated", "make": "made", "sink": "sank", "attack": "attacked",
    "end": "ended", "gain": "gained", "launch": "launched", "become": "became",
    "land": "landed", "resign": "resigned", "fall": "fell", "overthrow": "overthrew",
    "enter": "entered", "return": "returned",
}
_PASSIVE = set("admitted crowned executed founded signed adopted stormed assassinated proclaimed "
               "completed held reunified dissolved".split())


def _history_forms(instruction):
    # Convert the question to a claim while retaining the event and qualifiers.
    match = re.fullmatch(r"(?:I need the year for a timeline\. )?(?:In what|What) year (did|was|were) (.+)\?",
                         instruction)
    if not match:
        return
    auxiliary, event = match.groups()
    if event.endswith(" admitted as a US state"):
        state = event.removesuffix(" admitted as a US state")
        for phrase in ("became a US state", "was admitted to the Union", "became a state",
                       "was admitted as a state"):
            yield f"{state} {phrase} in {{}}"
    words = event.split()
    for i, word in enumerate(words):
        if auxiliary == "did" and word in _PAST:
            words[i] = _PAST[word]
        elif auxiliary != "did" and word in _PASSIVE:
            words.insert(i, auxiliary)
        else:
            continue
        yield " ".join(words) + " in {}"
        return


def _verified_forms(part):
    yield from ("{}", "It is {}", "It's {}", "The answer is {}")
    if part.get("task") == "history":
        yield from _history_forms(part["instruction"])
    for form in part["forms"]:
        yield form
        for pattern, alternatives in _CLAIMS:
            prefix, suffix = pattern.split("@")
            if form.startswith(prefix) and form.endswith(suffix):
                subject = form.removeprefix(prefix).removesuffix(suffix)
                for alternative in alternatives:
                    yield alternative.replace("@", subject)


def _responses(part):
    # Templates come from the question generator. Only the exact subject
    # and answer are allowed. No free text before or after a matched claim.
    for form in _verified_forms(part):
        for answer in part["answers"]:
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
