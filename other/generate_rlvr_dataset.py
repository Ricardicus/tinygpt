"""Build reproducible short-answer RLVR questions and answer keys offline."""
import argparse
import csv
import hashlib
from collections import Counter
import json
from pathlib import Path
import random
import sys
import tempfile
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlvr import read_questions, reward
from other.rlvr_natural import naturalize
from other.rlvr_dialogues import add_dialogues

# Small offline fact tables. Each subject stays in just one split.
# https://www.nationsonline.org/oneworld/capitals_europe.htm
CAPITALS = """
Austria Vienna
Belgium Brussels
Bulgaria Sofia
Croatia Zagreb
Denmark Copenhagen
Estonia Tallinn
Finland Helsinki
France Paris
Germany Berlin
Greece Athens
Hungary Budapest
Iceland Reykjavik
Ireland Dublin
Italy Rome
Latvia Riga
Lithuania Vilnius
Norway Oslo
Poland Warsaw
Portugal Lisbon
Romania Bucharest
Serbia Belgrade
Slovakia Bratislava
Slovenia Ljubljana
Spain Madrid
Sweden Stockholm
""".strip().splitlines()

# https://www.50states.com/statehood.htm
STATEHOOD = """
Alabama 1819
Alaska 1959
Arizona 1912
Arkansas 1836
California 1850
Colorado 1876
Florida 1845
Hawaii 1959
Idaho 1890
Illinois 1818
Indiana 1816
Iowa 1846
Kansas 1861
Kentucky 1792
Louisiana 1812
Michigan 1837
Minnesota 1858
Mississippi 1817
Missouri 1821
Montana 1889
Nebraska 1867
Nevada 1864
Ohio 1803
Oklahoma 1907
Oregon 1859
Tennessee 1796
Texas 1845
Utah 1896
Vermont 1791
Washington 1889
Wisconsin 1848
Wyoming 1890
""".strip().splitlines()

# Atomic numbers start at 1. https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html
ELEMENTS = """Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon
Sodium Magnesium Aluminum Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium
Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium
Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium Yttrium Zirconium Niobium
Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony
Tellurium Iodine Xenon Cesium Barium Lanthanum Cerium Praseodymium Neodymium Promethium
Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium
Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury Thallium Lead
Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium""".split()


# Symbols in atomic-number order from the same NIST table as ELEMENTS.
SYMBOLS = """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba
La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
At Rn Fr Ra Ac Th Pa U""".split()


def question(task, instruction, answer, verifier="exact", context=""):
    return dict(task=task, context=context, instruction=instruction,
                answers=[str(answer)], verifier=verifier)


def facts():
    for line in CAPITALS:
        country, city = line.split()
        row = question("geography", f"What is the capital of {country}? Reply only with the city name.", city)
        if city == "Reykjavik":
            row["answers"].append("Reykjavík")
        yield row
    for line in STATEHOOD:
        state, year = line.split()
        yield question("history", f"In what year was {state} admitted as a US state? Reply only with the year.",
                       year, "integer")
    for number, name in enumerate(ELEMENTS, 1):
        yield question("chemistry", f"What is the atomic number of {name.lower()}? Reply only with the integer.",
                       number, "integer")


NAMES = """Ada Alex Alice Amy Ana Ben Beth Bill Bob Carlo Chloe Dan David Diego Eli Emma
Eva Finn Grace Hana Hugo Ian Ida Ivan Jack Jane Jay John Joseph Kai Kim Leo Lena Liam
Lisa Lucy Luis Maya Max Mia Nina Noah Nora Omar Oscar Paul Peter Rosa Sam Sara Sofia
Tom Vera Will Yara Zoe""".split()
CITIES = "London Toronto Tokyo Boston Lima Sydney Delhi Cairo Nairobi Seoul Chicago Austin Denver Miami".split()
JOBS = "artist baker carpenter chef doctor farmer judge nurse pilot poet sailor teacher writer".split()


def arithmetic(rng):
    a, b = sorted(rng.sample(range(1, 1000), 2), reverse=True)
    op = rng.choice("+-*")
    result = {"+": a + b, "-": a - b, "*": a * b}[op]
    return (op, a, b), question("arithmetic", f"Calculate {a} {op} {b}. Reply only with the integer.",
                                result, "integer")


def logic(rng):
    names = rng.sample(NAMES, 4)
    clues = [f"{a} is older than {b}." for a, b in zip(names, names[1:])]
    rng.shuffle(clues)
    target = rng.choice(["oldest", "youngest"])
    return tuple(names), question("logic", f"Who is the {target}? Reply only with the name.",
                                  names[0 if target == "oldest" else -1], context=" ".join(clues))


def reading_pair(rng):
    """Swap who has the requested fact without changing name counts or sentence positions."""
    target, other, witness = rng.sample(NAMES, 3)
    city, second_city = rng.sample(CITIES, 2)
    job, second_job = rng.sample(JOBS, 2)

    def home(person, place):
        return f"{person} lives in {place}."

    def work(person, role):
        article = "an" if role == "artist" else "a"
        return f"{person} works as {article} {role}."

    ask_job = rng.choice([True, False])
    query = f"What is {target}'s job?" if ask_job else f"In which city does {target} live?"
    query += " Use only the context. Reply with one word or Unknown if the answer is missing."
    extra = [home(witness, second_city), work(witness, second_job)]
    hobbies = rng.sample(["hiking", "chess", "swimming", "music", "painting", "cycling"], 3)
    for name in (target, other, witness):
        if rng.choice([True, False]):
            extra.append(f"{name} enjoys {hobbies.pop()}.")
    if rng.choice([True, False]):
        extra.append(f"{target} has a {rng.choice(['dog', 'cat', 'rabbit'])}.")
    order = list(range(len(extra) + 2))
    rng.shuffle(order)
    pair = []
    for known in (True, False):
        facts = ([work(target, job), home(other, city)] if known == ask_job
                 else [home(target, city), work(other, job)])
        facts.extend(extra)
        passage = " ".join(facts[i] for i in order)
        answer = (job if ask_job else city) if known else "Unknown"
        pair.append(question("reading" if known else "unanswerable", query, answer, context=passage))
    return pair


def reading(rng):
    row = rng.choice(reading_pair(rng))
    return tuple(sorted(row["context"].rstrip(".").split(". "))), row


def instructions(rng):
    numbers = rng.sample(range(100), 5)
    descending = rng.choice([True, False])
    order = "descending" if descending else "ascending"
    prompt = f"Sort {numbers} in {order} order. Return only a JSON array of integers."
    return tuple(sorted(numbers)), question("instructions", prompt,
                                             json.dumps(sorted(numbers, reverse=descending)), "json_array")


def physics(rng):
    speed, seconds = rng.randint(1, 500), rng.randint(1, 1000)
    prompt = (f"A vehicle moves at {speed} meters per second for {seconds} seconds. "
              "How many meters does it travel? Reply only with the integer.")
    return (speed, seconds), question("physics", prompt, speed * seconds, "integer")


def biology(rng):
    strand = "".join(rng.choices("ACGT", k=10))
    complement = strand.translate(str.maketrans("ACGT", "TGCA"))
    prompt = (f"Give the DNA complement of {strand} in the same left-to-right order. "
              "Pair A with T and C with G. Reply only with uppercase letters.")
    return min(strand, complement), question("biology", prompt, complement, "literal")


def additional_facts():
    templates = {
        "geography": "What is the capital of {}? Reply only with the city name.",
        "history": "{} Reply only with the year.",
        "literature": "Who wrote the book {}? Reply only with the author's name.",
    }
    source = Path(__file__).with_name("rlvr_facts.txt")
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            task = line[1:-1]
            continue
        subject, answer, *aliases = line.split("|")
        row = question(task, templates[task].format(subject), answer,
                       "integer" if task == "history" else "exact")
        row["answers"].extend(aliases)
        yield row


KNOWLEDGE_PATH = Path(__file__).with_name("rlvr_knowledge.tsv")
# Each row represents one subject and one relationship. Source IDs remain
# available in the JSONL for audits, never in the prompt given to the model.
KNOWLEDGE_PROMPTS = {
    **{task: (task, "What is the term for {}?") for task in
       ("life_science", "earth_science", "physical_science", "space", "everyday")},
    "measurement": ("measurement", "What instrument measures {}?"),
    "tools": ("tools", "What tool would you use to {}?"),
    "kitchen": ("kitchen", "What kitchen item would you use to {}?"),
    "occupations": ("occupations", "What do you call someone who {}?"),
    "young_animals": ("young_animals", "What do you call the young of {}?"),
    "film": ("general", "Who directed the film {}? Reply only with the name."),
    "game": ("general", "Who developed the video game {}? Reply only with the name."),
    "city": ("cities", "Which country is the city of {} in? Reply only with the country name."),
    "book": ("books", 'Who wrote "{}"? Reply only with the author\'s name.'),
    "painting": ("art", 'Who painted "{}" in the collection of the Museum of Modern Art in New York? '
                 'Reply only with the artist\'s name.'),
    "battle": ("battles", "In what year did the {} take place? Reply only with the year."),
    "nobel": ("science", "In which field did {} win a Nobel Prize? Reply only with the field."),
    "constellation": ("astronomy", "In which constellation is the star {}? Reply only with the constellation."),
    "languages": ("technology", "Who designed the programming language {}? Reply only with the name."),
    "software": ("technology", "Who developed the operating system {}? Reply only with the name."),
}


def knowledge_facts(path=KNOWLEDGE_PATH, *, include_subject=False):
    seen_ids, subjects = set(), set()
    with path.open(encoding="utf-8") as source:
        reader = csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != ["relation", "source_id", "subject", "answers"]:
            raise ValueError(f"{path} has an invalid knowledge bank header")
        for index, record in enumerate(reader, 2):
            if None in record or not all(record.values()):
                raise ValueError(f"{path} line {index} has missing or extra fields")
            relation, subject = record["relation"], record["subject"]
            source_id = record["source_id"]
            answers = record["answers"].split("|")
            normalized = "".join(c for c in unicodedata.normalize("NFKD", subject.casefold()) if c.isalnum())
            if (not normalized or not source_id or source_id in seen_ids or normalized in subjects
                    or relation not in KNOWLEDGE_PROMPTS or not all(answers)):
                raise ValueError(f"{path} line {index} has a duplicate or invalid fact")
            seen_ids.add(source_id)
            subjects.add(normalized)
            task, template = KNOWLEDGE_PROMPTS[relation]
            verifier = "integer" if relation == "battle" else "exact"
            row = question(task, template.format(subject), answers[0], verifier)
            row["answers"] = answers
            row["source_id"] = source_id
            row["relation"] = relation
            if include_subject:
                row["subject"] = subject
            if not all(reward(row, a) for a in answers):
                raise ValueError(f"{path} line {index} has an invalid answer")
            yield row


def split_facts(rows, splits, rng, validation_fraction, test_fraction=0.2):
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for group in by_task.values():
        rng.shuffle(group)
        n = max(1, int(len(group) * validation_fraction))
        m = n + max(1, int(len(group) * test_fraction))
        splits["validation"].extend(group[:n])
        splits["test"].extend(group[n:m])
        splits["train"].extend(group[m:])


def interleave_tasks(rows):
    # Round-robin across shuffled topics so even short benchmarks include each task.
    groups = {}
    for row in rows:
        groups.setdefault(row["task"], []).append(row)
    rows.clear()
    while any(groups.values()):
        rows.extend(group.pop() for group in groups.values() if group)


def fact_variants(rows, rng):
    """Derive questions only from facts already assigned to this split."""
    groups = {}
    for row in rows:
        groups.setdefault(row["task"], []).append(row)
    for task, group in groups.items():
        rng.shuffle(group)
        for i, row in enumerate(group):
            query = row["instruction"].split("? Reply only")[0] + "?"
            answers = row["answers"]
            if task == "chemistry":
                element = query.removeprefix("What is the atomic number of ")[:-1]
                reverse = question("elements", f"Which element has atomic number {answers[0]}? "
                                   "Reply only with the element name.", element)
                aliases = {"aluminum": "aluminium", "cesium": "caesium", "sulfur": "sulphur"}
                if element in aliases:
                    reverse["answers"].append(aliases[element])
                yield reverse
                symbol = SYMBOLS[int(answers[0]) - 1]
                yield question("symbols", f"What is the chemical symbol for {element}? "
                               "Use standard capitalization. Reply only with the symbol.", symbol, "literal")
                yield dict(reverse, instruction=f"Which element has the symbol {symbol}? "
                           "Reply only with the element name.")
            elif task == "geography":
                country = query.removeprefix("What is the capital of ")[:-1]
                reverse = question("countries", f"Which country is {answers[0]} the capital of? "
                                   "Reply only with the country name.", country.removeprefix("the "))
                if country.startswith("the "):
                    reverse["answers"].append(country)
                yield reverse

            # Both labels occur for every question. Use plausible distractors
            # from the same domain and exclude aliases and repeated dates.
            alternatives = [r for r in group if not set(answers).intersection(r["answers"])]
            other = rng.choice(alternatives)
            for candidate, label in [(answers[0], "Yes"), (other["answers"][0], "No")]:
                yield question("fact_check", f"{query} Is the proposed answer '{candidate}' correct? "
                               "Reply only Yes or No.", label)

            # Use two distinct facts. Accept aliases but require both answers in order.
            if i % 2 == 0:
                second = other["instruction"].split("? Reply only")[0] + "?"
                pair = question("two_part", f"{query} {second} Reply with both answers in order, "
                                "separated by a semicolon.", "")
                pair["answers"] = [a + sep + b for a in answers for b in other["answers"]
                                   for sep in ("; ", ";")]
                yield pair


def premise_pair(rng):
    # Ask about both a participant and a nonparticipant in the same scene.
    # A name alone should never predict which answer is correct.
    people = rng.sample(NAMES, 4)
    medals = ["gold", "silver", "bronze"]
    results = [f"{person} won {medal}." for person, medal in zip(people, medals)]
    results.append(f"{people[3]} watched from the stands and did not compete.")
    rng.shuffle(results)
    context = "Race results. " + " ".join(results)
    winner = rng.randrange(3)
    for index, answer in [(winner, medals[winner]), (3, "None")]:
        yield question("premise", f"Which medal did {people[index]} win? Use only the context. "
                       "Reply with the medal or None if they did not win one.", answer, context=context)


def expanded_splits(splits, seed):
    rng = random.Random(seed)
    # Sample without replacement from canonical operands. Swapping the
    # operands of a commutative operation cannot create a held-out example.
    calculations = []
    for op, limit in [("+", 24), ("-", 24), ("*", 15)]:
        group = []
        for a in range(1, limit + 1):
            for b in range(1, a + 1):
                result = {"+": a + b, "-": a - b, "*": a * b}[op]
                group.append(question("arithmetic", f"What is {a} {op} {b}? Reply only with the integer.",
                                      result, "integer"))
        rng.shuffle(group)
        calculations.append(group)
    conversions = []
    for source, target, scale in [
        ("minutes", "seconds", 60), ("hours", "minutes", 60), ("days", "hours", 24),
        ("weeks", "days", 7), ("meters", "centimeters", 100), ("kilometers", "meters", 1000),
        ("liters", "milliliters", 1000), ("kilograms", "grams", 1000),
    ]:
        for amount in range(2, 32):
            conversions.append(question("units", f"How many {target} are in {amount} {source}? "
                                        "Reply only with the integer.", amount * scale, "integer"))
    rng.shuffle(conversions)
    contexts = set()
    for split in ("validation", "test", "train"):
        rows = splits[split]
        variants = list(fact_variants(rows, rng))
        rows.extend(variants)
        for _ in range(80 if split == "train" else 8):
            while True:
                pair = list(premise_pair(rng))
                scene = pair[0]["context"]
                if scene not in contexts:
                    contexts.add(scene)
                    rows.extend(pair)
                    break
        for pool in [*calculations, conversions]:
            count = len(pool) if split == "train" else 10
            rows.extend(pool.pop() for _ in range(count))

        # Balance missing and answerable contexts. Keep an entire scene in
        # one split even if the order of its sentences changes.
        for _ in range(160 if split == "train" else 16):
            while True:
                pair = reading_pair(rng)
                keys = {tuple(sorted(row["context"].rstrip(".").split(". "))) for row in pair}
                if keys.isdisjoint(contexts):
                    contexts.update(keys)
                    rows.extend(pair)
                    break


def generate(output, train=100000, validation=1000, test=1000, seed=42, facts_only=False, expanded=False,
             knowledge=False, natural=False):
    if natural and not (expanded or facts_only or knowledge):
        expanded = knowledge = True
    if facts_only and expanded:
        raise ValueError("Choose only one fixed dataset mode")
    output = Path(output)
    if min(train, validation, test) < 1 or train + validation + test > 1000000:
        raise ValueError("Use positive synthetic counts totalling at most 1,000,000")
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    # Partition legacy facts first to preserve the original mixed dataset's split assignments.
    if not knowledge or expanded or facts_only:
        split_facts(facts(), splits, rng, 0.2)
    counts = {"validation": validation, "test": test, "train": train}
    if facts_only or expanded:
        split_facts(additional_facts(), splits, rng, 0.3)
    if facts_only or expanded or knowledge:
        counts = dict.fromkeys(counts, 0)
    if expanded:
        expanded_splits(splits, seed)
    prefix = "expanded-" if expanded else "facts-" if facts_only else ""
    bank = None
    if knowledge:
        prefix += "knowledge-"
        records = list(knowledge_facts(include_subject=natural))
        bank = {"facts": len(records), "sha256": hashlib.sha256(KNOWLEDGE_PATH.read_bytes()).hexdigest()}
        # Keep bank membership identical whether generated alone or with the
        # older datasets. Never pass the new rows through fact_variants.
        split_facts(records, splits, random.Random(seed), 0.05, 0.05)
    if natural:
        prefix += "natural-"
        for split, rows in splits.items():
            splits[split] = naturalize(rows, random.Random(f"{seed}-{split}"))
    if expanded and natural:
        add_dialogues(splits, seed, NAMES, CITIES)
    # Older reading datasets have the same counts but reveal the answerability
    # label via name frequency. Never silently reuse those files.
    context_version = 2 if expanded or not (facts_only or knowledge) else None
    if output.exists():
        try:
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            if (manifest.get("facts_only", False) != facts_only
                    or manifest.get("expanded", False) != expanded
                    or manifest.get("natural", False) != natural):
                raise ValueError("different dataset mode")
            if manifest.get("context_version") != context_version:
                raise ValueError("different context version")
            if manifest.get("knowledge") != bank:
                raise ValueError("different knowledge bank or dataset mode")
            if manifest["seed"] != seed:
                raise ValueError("different seed")
            for split, count in counts.items():
                expected = manifest["splits"][split]
                if sum(expected.values()) != count + len(splits[split]):
                    raise ValueError(f"different {split} size")
                path = output / f"{split}.jsonl"
                actual = Counter(row["task"] for row in read_questions(path))
                if dict(actual) != expected:
                    raise ValueError(f"{path} does not match the manifest")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise FileExistsError(f"Cannot reuse {output} ({exc}). Choose a new --output directory.") from exc
        print(f"Reusing verified dataset at {output} (seed {seed}).")
        for split in counts:
            print(f"{split}: {sum(manifest['splits'][split].values()):,} questions")
        return manifest

    seen = set()
    builders = [arithmetic, logic, reading, reading, instructions, biology, physics]
    metadata = {"seed": seed, "splits": {}}
    if context_version:
        metadata["context_version"] = context_version
    if facts_only:
        metadata["facts_only"] = True
    if expanded:
        metadata["expanded"] = True
    if natural:
        metadata["natural"] = True
    if knowledge:
        metadata["knowledge"] = bank
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        # Keep held-out files fixed when scaling up the training split.
        for split, count in counts.items():
            rows = splits[split]
            for i in range(count):
                builder = builders[i % len(builders)]
                while True:
                    key, row = builder(rng)
                    identity = (builder.__name__, key)
                    if identity not in seen:
                        seen.add(identity)
                        break
                rows.append(row)
            rng.shuffle(rows)
            if facts_only or expanded or knowledge:
                interleave_tasks(rows)
            with (Path(tmp) / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for index, row in enumerate(rows):
                    row["id"] = f"{prefix}{split}-{index:07d}"
                    if not reward(row, row["answers"][0]):
                        raise ValueError(f"Invalid answer key for {row['id']}")
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            metadata["splits"][split] = dict(Counter(row["task"] for row in rows))
            print(f"{split}: {len(rows):,} questions")
            rows.clear()
        (Path(tmp) / "manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        Path(tmp).rename(output)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__ + " Defaults to --expanded --knowledge --natural.")
    parser.add_argument("--output", type=Path, help="Output directory (default depends on dataset mode)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--expanded", action="store_true",
                       help="Include answer checks, paired questions, math, units, reading and (in natural mode) chat history.")
    modes.add_argument("--facts-only", action="store_true",
                        help="Use fixed factual questions only, interleaved by topic.")
    parser.add_argument("--natural", action=argparse.BooleanOptionalAction, default=None,
                        help="Vary questions, score complete sentences and add paired questions. "
                             "Enabled by default except with custom synthetic counts. "
                             "Use --no-natural for the original datasets.")
    parser.add_argument("--knowledge", action="store_true",
                        help="Use the offline fact bank alone or add it to --expanded or --facts-only.")
    parser.add_argument("--seed", type=int, default=42)
    for split, default in (("train", 100000), ("validation", 1000), ("test", 1000)):
        parser.add_argument(f"--{split}", type=int, default=argparse.SUPPRESS,
                            help=f"Synthetic {split} questions, plus fixed factual questions (default {default})")
    args = parser.parse_args(argv)
    custom_counts = any(hasattr(args, s) for s in ("train", "validation", "test"))
    if args.natural is None:
        args.natural = not custom_counts
    if args.natural and not (args.facts_only or args.expanded or args.knowledge):
        args.expanded = args.knowledge = True
    if custom_counts and (args.facts_only or args.expanded or args.knowledge):
        parser.error("These modes use fixed split sizes. Omit synthetic question counts.")
    if args.output is None:
        name = "rlvr-expanded" if args.expanded else "rlvr-facts" if args.facts_only else "rlvr"
        if args.knowledge:
            name += "-knowledge"
        if args.natural:
            name += "-natural"
        if args.knowledge:
            name += "-v3"
        elif args.expanded or not args.facts_only:
            name += "-v2"
        args.output = Path("datasets") / name
    try:
        generate(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
