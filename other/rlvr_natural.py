"""Alternate phrasings and closed answer forms for the offline RLVR generator."""
from collections import defaultdict
import re


# @ is the subject. {} is filled only by the verifier, never in the prompt.
# The last entry is a joint question about two subjects, in the specified order.
TEMPLATES = {
    **{task: (
        ["What do we call @?", "What's the name for @?", "Can you name @?",
         "What term describes @?", "I'm looking for the term for @. What is it?"],
        ["@ is called {}", "@ is known as {}", "The term is {}", "The term for @ is {}",
         "The name is {}", "It's called {}", "This is called {}", "That's called {}"],
        "Give the names for @ and for #, in that order.")
        for task in ("life_science", "earth_science", "physical_science", "space", "everyday")},
    "measurement": (
        ["What instrument measures @?", "How would you measure @? Name the instrument.",
         "Which device would you use to measure @?"],
        ["{} measures @", "You can use {} to measure @", "I'd use {}", "You can use {}"],
        "Which instruments measure @ and #, respectively?"),
    **{task: (
        [f"Which {item} would you use to @?", "I need to @. What should I use?",
         "What would help me @?", f"Can you name a {item} used to @?"],
        ["You can use {}", "Use {}", "I'd use {}", "You should use {}", "You could use {}",
         "I would use {}", "You can use {} to @", "{} is used to @"],
        "What would you use to @, and what would you use to #? Answer in order.")
        for task, item in (("tools", "tool"), ("kitchen", "kitchen item"))},
    "occupations": (
        ["What do you call someone who @?", "What's the job title of someone who @?",
         "Which professional @?"],
        ["Someone who @ is called {}", "Someone who @ is {}", "{} @", "That would be {}"],
        "Name the two jobs in order. Who @? Who #?"),
    "young_animals": (
        ["What do you call the young of @?", "What's the name for the offspring of @?",
         "What is the young of @ called?"],
        ["The young of @ is called {}", "The offspring of @ is called {}", "It's called {}",
         "The young of @ is {}", "The offspring of @ is {}"],
        "What are the young of @ and # called, respectively?"),
    "city": (
        ["Which country is @ in?", "Where is @? I'm looking for the country.",
         "If I visited the city of @, which country would I be in?",
         "I found @ on a map. Which country is it part of?",
         "What country is home to the city of @?", "In which country would I find @?"],
        ["@ is in {}", "@ is located in {}", "The city of @ is in {}", "You would be in {}"],
        "Which countries are @ and # in, respectively?"),
    "book": (
        ['Who wrote "@"?', 'Who is the author of "@"?', 'Whose work is "@"?',
         'Can you remind me who wrote "@"?', 'I have a copy of "@". Who wrote it?',
         'Which writer is credited with "@"?'],
        ['{} wrote "@"', '"@" was written by {}', 'The author of "@" is {}',
         '{} wrote @', '@ was written by {}', 'The author is {}'],
        'Who wrote "@" and who wrote "#"?'),
    "painting": (
        ['Who painted the work "@" in MoMA’s collection?', 'Which artist made the painting "@" in New York’s MoMA collection?',
         'I saw "@" at the Museum of Modern Art in New York. Who painted it?',
         'Who is the artist behind MoMA’s painting "@"?', 'Whose painting is "@" in the MoMA collection?'],
        ['{} painted "@"', '"@" was painted by {}', 'The artist is {}',
         '{} painted @', '@ was painted by {}', 'The painting is by {}'],
        'Who painted the MoMA works "@" and "#", respectively?'),
    "battle": (
        ["When did the @ take place? Give the year.", "What year was the @?",
         "I'm making a timeline. Which year should I put next to the @?",
         "In which year was the @ fought?", "Can you date the @ to a year?"],
        ["The @ took place in {}", "The @ was fought in {}", "The @ occurred in {}",
         "The @ happened in {}", "It took place in {}", "In {}"],
        "In which years did the @ and the # take place, respectively?"),
    "nobel": (
        ["Which Nobel Prize did @ win?", "What field was @ awarded a Nobel Prize in?",
         "@ won a Nobel Prize. In which field?", "What was @'s Nobel Prize category?",
         "I know @ was a Nobel laureate. What was the field?"],
        ["@ won the Nobel Prize in {}", "@ received the Nobel Prize in {}",
         "The Nobel Prize in {}", "It was in {}", "The field was {}"],
        "Which Nobel Prize fields were @ and # recognized in, respectively?"),
    "constellation": (
        ["What constellation is the star @ in?", "Where would I find the star @? Name the constellation.",
         "Which constellation contains the star @?", "Looking at a star chart, which constellation includes @?"],
        ["@ is in {}", "@ is in the constellation {}", "The star @ is in {}", "{} contains @"],
        "Which constellations contain the stars @ and #, respectively?"),
    "software": (
        ["Who developed the operating system @?", "Which developer is behind the @ operating system?",
         "The operating system @ was developed by whom?", "Who developed @, the operating system?"],
        ["{} developed @", "@ was developed by {}", "The developer is {}", "It was developed by {}"],
        "Who developed the operating systems @ and #, respectively?"),
    "languages": (
        ["Who designed the programming language @?", "Who is credited with designing @?",
         "Which designer is associated with the programming language @?", "Who was behind the design of the @ programming language?"],
        ["{} designed @", "@ was designed by {}", "The designer is {}", "It was designed by {}"],
        "Who designed the programming languages @ and #, respectively?"),
    "film": (
        ["Who directed the film @?", "Who was the director of @?", "Which filmmaker directed @?"],
        ["{} directed @", "@ was directed by {}", "The director was {}", "The director is {}"],
        "Who directed the films @ and #, respectively?"),
    "game": (
        ["Who developed the video game @?", "Which developer made the game @?", "Who is credited with developing the game @?"],
        ["{} developed @", "@ was developed by {}", "The developer was {}", "The developer is {}"],
        "Who developed the games @ and #, respectively?"),
    "geography": (
        ["What is the capital of @?", "Which city is the capital of @?", "Remind me, what's the capital of @?",
         "If I traveled to the capital of @, which city would I visit?", "Name the capital city of @."],
        ["The capital of @ is {}", "{} is the capital of @", "{} is the capital city of @",
         "The capital city of @ is {}", "@'s capital is {}"],
        "What are the capitals of @ and #, respectively?"),
    "countries": (
        ["Which country is @ the capital of?", "@ is the capital of what country?",
         "I know @ is a capital city. Which country does it belong to?"],
        ["@ is the capital of {}", "@ is the capital city of {}", "{}'s capital is @"],
        "Which countries have @ and # as their capitals, respectively?"),
    "chemistry": (
        ["What is the atomic number of @?", "How many protons does an atom of @ have?",
         "Where is @ on the periodic table? Give its atomic number."],
        ["The atomic number of @ is {}", "@ has atomic number {}", "@ has {} protons",
         "The atomic number is {}"],
        "What are the atomic numbers of @ and #, in that order?"),
    "number": (
        ["Which element has atomic number @?", "What element has @ protons in its nucleus?",
         "On the periodic table, which element is number @?"],
        ["{} has atomic number @", "The element is {}", "Element @ is {}"],
        "Name the elements with atomic numbers @ and #, in that order."),
    "symbol": (
        ["Which element has the symbol @?", "What does @ stand for on the periodic table?",
         "Which chemical element is represented by @?"],
        ["@ stands for {}", "@ is the symbol for {}", "The element is {}"],
        "Which elements do the symbols @ and # represent, respectively?"),
}


def _sentence(row, prompt, forms):
    return dict(row, instruction=prompt, verifier="sentence", forms=forms)


def _other(row, rng):
    task = row["task"]
    query = row["instruction"].split("? ")[0] + "?"
    if task == "arithmetic":
        a, op, b = query.removeprefix("What is ").removesuffix("?").split()
        word = {"+": "plus", "-": "minus", "*": "times"}[op]
        expr = f"{a} {op} {b}"
        words = f"{a} {word} {b}"
        prompt = rng.choice([f"How much is {words}?", f"What's {expr}?", f"Calculate {expr}.",
                             f"Can you work out {words} for me?", f"What does {expr} equal?"])
        return _sentence(row, prompt, [expr + " = {}", expr + " equals {}", words + " is {}",
                                       words + " equals {}", "The result is {}"])
    if task == "units":
        target, amount, unit = re.fullmatch(r"How many (\w+) are in (\d+) (\w+)\?", query).groups()
        source = f"{amount} {unit}"
        prompt = rng.choice([query, f"Convert {source} to {target}.", f"How many {target} make up {source}?"])
        return _sentence(row, prompt, ["{} " + target, source + " is {} " + target,
                                       source + " equals {} " + target, f"There are {{}} {target} in {source}"])
    if task == "history":
        prompt = rng.choice([query, query.replace("In what year", "What year"),
                             "I need the year for a timeline. " + query])
        forms = ["In {}", "The year was {}", "It happened in {}", "It was in {}"]
        if query.startswith("In what year was "):
            subject = query.removeprefix("In what year was ")[:-1]
            for verb in ("admitted", "born", "founded", "signed", "assassinated", "published",
                         "launched", "built", "established", "crowned", "executed", "completed"):
                if " " + verb in subject:
                    forms.append(subject.replace(" " + verb, " was " + verb, 1) + " in {}")
                    break
        elif query.startswith("In what year did "):
            subject = query.removeprefix("In what year did ")[:-1]
            for verb, past in (("begin", "began"), ("end", "ended"), ("take place", "took place"),
                               ("occur", "occurred"), ("fall", "fell")):
                if subject.endswith(" " + verb):
                    forms.append(subject.removesuffix(verb) + past + " in {}")
                    break
        return _sentence(row, prompt, forms)
    if task == "fact_check":
        stem, proposal = row["instruction"].split("? Is the proposed answer ")
        candidate = proposal.split(" correct?")[0]
        prompt = rng.choice([f"{stem}? I think it's {candidate}. Am I right?",
                             f"Check this answer for me. {stem}? My answer is {candidate}. Is that correct?",
                             f"{stem}? Would {candidate} be correct?"])
        forms = (["{}, that's correct", "{}, that is correct", "{}, you're right"]
                 if row["answers"] == ["Yes"] else ["{}, that's incorrect", "{}, that is incorrect", "{}, that's wrong"])
        return _sentence(row, prompt, forms)
    if task in ("reading", "unanswerable", "premise"):
        row = dict(row, context=row["context"].replace("as a artist", "as an artist"))
        # Matched scenes use identical wording regardless of answerability.
        if task == "premise":
            query = rng.choice([query, "Based on the passage, " + query[0].lower() + query[1:]])
        else:
            query += " If the passage doesn't say, answer Unknown."
        if task == "premise":
            name = row["instruction"].split()[3]
            forms = ([name + " did not compete", name + " did not win a medal"] if row["answers"] == ["None"]
                     else [name + " won {}", name + " won the {} medal", "The {} medal"])
        elif task == "unanswerable":
            forms = ["The passage does not say", "It is not stated", "The answer is unknown"]
        elif "job?" in query:
            name = row["instruction"].split()[2].split("'")[0]
            article = "an" if row["answers"][0] == "artist" else "a"
            forms = [name + " works as " + article + " {}", name + " is " + article + " {}"]
        else:
            name = row["instruction"].split()[4]
            forms = [name + " lives in {}"]
        return _sentence(row, query + " Use only the context.", forms)
    # Keep case-sensitive chemical symbols and explicit formatting exercises strict.
    return row


def _pair(prompt, first, second, context=""):
    parts = [{k: row[k] for k in ("answers", "forms")} for row in (first, second)]
    row = dict(task="two_part", instruction=prompt, context=context, verifier="pair",
               answers=["; ".join(p["answers"][0] for p in parts)], parts=parts)
    if "source_id" in first:
        row["source_ids"] = [first["source_id"], second["source_id"]]
    return row


def _context_pairs(rows):
    for row in rows:
        if row["task"] != "reading":
            continue
        passage = row["context"]
        for name, city in re.findall(r"(\w+) lives in (\w+)\.", passage):
            match = re.search(rf"\b{name} works as an? (\w+)\.", passage)
            if match:
                job = match.group(1)
                article = "an" if job == "artist" else "a"
                yield _pair(f"Where does {name} live and what is {name}'s job? Use only the passage.",
                            dict(answers=[city], forms=[name + " lives in {}"]),
                            dict(answers=[job], forms=[name + " works as " + article + " {}",
                                                       name + " is " + article + " {}",
                                                       "works as " + article + " {}", article + " {}"]), passage)
                break


def naturalize(rows, rng):
    """Vary the wording after partitioning so each pair stays inside one split."""
    result = []
    groups = defaultdict(list)
    for row in rows:
        task = row["task"]
        kind = row.get("relation", task)
        if "subject" in row:
            subject = row["subject"]
            # Distinguish the physics laureate from the economist Robert Wilson.
            if row["source_id"] == "Q171034":
                subject = "Robert Woodrow Wilson"
        elif task in ("geography", "literature", "chemistry", "countries", "elements"):
            query = row["instruction"].split("? Reply only")[0]
            if task == "geography":
                subject = query.removeprefix("What is the capital of ")
            elif task == "literature":
                subject = query.removeprefix("Who wrote the book ")
                kind = "book"
            elif task == "chemistry":
                subject = query.removeprefix("What is the atomic number of ")
            elif task == "countries":
                subject = query.removeprefix("Which country is ").removesuffix(" the capital of")
            else:
                kind, subject = query.split()[-2:]
        else:
            result.append(_other(row, rng))
            continue
        prompts, forms, _ = TEMPLATES[kind]
        prompt = rng.choice(prompts).replace("@", subject)
        names = [subject]
        if kind in ("film", "game"):
            names.append(subject.rsplit(" (", 1)[0])
        single = _sentence(row, prompt, list(dict.fromkeys(
            form.replace("@", name) for name in names for form in forms)))
        result.append(single)
        groups[task, kind].append((subject, single))

    # Roughly one new paired question per four factual records. Avoid identical
    # targets (e.g. two cities in the same country) and repeated subjects.
    for (_, kind), group in groups.items():
        rng.shuffle(group)
        for i in range(len(group) // 4):
            a, first = group[i]
            b, second = group[-1 - i]
            if not set(first["answers"]).isdisjoint(second["answers"]):
                continue
            joint = TEMPLATES[kind][2].replace("#", b).replace("@", a)
            separate = first["instruction"] + " " + second["instruction"]
            prompt = rng.choice([joint, joint, separate, "Two quick questions. " + separate])
            result.append(_pair(prompt, first, second))
    result.extend(list(_context_pairs(result)))
    return result
