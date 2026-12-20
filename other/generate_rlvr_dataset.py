"""Build reproducible short-answer RLVR questions and answer keys offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlvr import read_questions, reward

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


def reading(rng):
    people = rng.sample(NAMES, 3)
    cities = rng.sample(CITIES, 3)
    jobs = rng.sample(JOBS, 3)
    missing, other, distractor = rng.sample(range(3), 3)
    ask_job = rng.choice([True, False])
    sentences = []
    for i, person in enumerate(people):
        facts = [f"{person} lives in {cities[i]}.", f"{person} works as a {jobs[i]}."]
        if i == missing:
            facts.pop(int(ask_job))
        elif i == distractor:
            facts.pop(int(not ask_job))
        sentences.extend(facts)
    rng.shuffle(sentences)
    target = rng.choice([missing, other])
    if ask_job:
        query, answer = f"What is {people[target]}'s job?", jobs[target]
    else:
        query, answer = f"In which city does {people[target]} live?", cities[target]
    if target == missing:
        answer = "Unknown"
    task = "unanswerable" if target == missing else "reading"
    instruction = query + " Use only the context. Reply with one word or Unknown if the answer is missing."
    return tuple(sorted(sentences)), question(task, instruction, answer, context=" ".join(sentences))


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


def split_facts(rows, splits, rng, validation_fraction):
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for group in by_task.values():
        rng.shuffle(group)
        n = max(1, int(len(group) * validation_fraction))
        m = n + max(1, len(group) // 5)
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


def generate(output, train=100000, validation=1000, test=1000, seed=42, facts_only=False):
    output = Path(output)
    if min(train, validation, test) < 1 or train + validation + test > 1000000:
        raise ValueError("Use positive synthetic counts totalling at most 1,000,000")
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    # Partition legacy facts first to preserve the original mixed dataset's split assignments.
    split_facts(facts(), splits, rng, 0.2)
    counts = {"validation": validation, "test": test, "train": train}
    if facts_only:
        split_facts(additional_facts(), splits, rng, 0.3)
        counts = dict.fromkeys(counts, 0)
    if output.exists():
        try:
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("facts_only", False) != facts_only:
                raise ValueError("different dataset mode")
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
    if facts_only:
        metadata["facts_only"] = True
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
            if facts_only:
                interleave_tasks(rows)
            with (Path(tmp) / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for index, row in enumerate(rows):
                    prefix = "facts-" if facts_only else ""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Defaults to datasets/rlvr or datasets/rlvr-facts")
    parser.add_argument("--facts-only", action="store_true",
                        help="Use fixed factual questions only, interleaved by topic.")
    parser.add_argument("--seed", type=int, default=42)
    for split, default in (("train", 100000), ("validation", 1000), ("test", 1000)):
        parser.add_argument(f"--{split}", type=int, default=argparse.SUPPRESS,
                            help=f"Synthetic {split} questions, plus fixed factual questions (default {default})")
    args = parser.parse_args()
    if args.facts_only and any(hasattr(args, s) for s in ("train", "validation", "test")):
        parser.error("--facts-only uses fixed split sizes. Omit synthetic question counts.")
    if args.output is None:
        args.output = Path("datasets/rlvr-facts" if args.facts_only else "datasets/rlvr")
    try:
        generate(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
