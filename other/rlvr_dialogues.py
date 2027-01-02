"""Generate matched follow-ups using the same prompt sections as the chat app."""
import random

from chat_app.prompt import chat_sections


COLORS = "red blue green purple yellow brown pink orange black white silver gold".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
PETS = "Pixel Biscuit Pepper Milo Scout Daisy Honey Bruno Rusty Luna Ruby Coco Olive Bear".split()
EVENTS = ["piano lesson", "book club", "team meeting", "tennis match", "driving lesson",
          "choir rehearsal", "interview", "photography class", "dance class", "concert"]


def _answer(value, *forms):
    return {"answers": [value], "forms": list(forms)}


def _example(scenario, turns, prompt, *parts):
    context, instruction = chat_sections(turns, prompt)
    row = dict(task="conversation", scenario=scenario, context=context, instruction=instruction)
    if len(parts) == 1:
        return dict(row, verifier="sentence", **parts[0])
    return dict(row, verifier="pair", parts=list(parts),
                answers=["; ".join(p["answers"][0] for p in parts)])


def _dialogues(rng, scenario, names, cities):
    """Same final question, two histories with the relevant values exchanged."""
    friend, other = rng.sample(names, 2)
    city, destination, stop = rng.sample(cities, 3)
    event, appointment = rng.sample(EVENTS, 2)
    day, next_day, spare = rng.sample(DAYS, 3)
    color, second_color = rng.sample(COLORS, 2)
    dog, cat = rng.sample(PETS, 2)
    age, other_age = rng.sample(range(2, 13), 2)
    original = rng.choice([True, False])
    first_stop = rng.choice([True, False])
    relative = rng.choice(["cousin", "neighbor"])
    pet = rng.choice(["dog", "cat"])
    target = rng.choice([friend, other])
    prompts = {
        "preference": ["What's my favorite color?", "Which color did I say I like best?"],
        "correction": ([f"When was my {event} originally scheduled?", f"What was the original day for my {event}?"]
                       if original else [f"When is my {event} now?", f"Which day is my {event} on after the change?"]),
        "suggestion": (["Which city did you suggest for my first stop?", "Where did you suggest I go first?"]
                       if first_stop else ["Which city did you recommend for the second stop?",
                                           "Where did you suggest I go after the first stop?"]),
        "missing": [f"Where does {target} live?", f"Which city is {target}'s home?"],
        "two_details": [f"What is my {pet}'s name and how old is my {pet}?",
                        f"Remind me of my {pet}'s name and age, in that order."],
        "reference": [f"Where does my {relative} live?", f"Which city is my {relative} based in?"],
    }
    question = rng.choice(prompts[scenario])
    if scenario == "missing":
        question += " Use only what I told you."
    fillers = [
        (f"I'm taking a train to {stop} soon.", "Have a good trip!"),
        (f"My {appointment} is on {spare}.", "Thanks for letting me know."),
    ]
    rng.shuffle(fillers)
    extras = fillers[:rng.randint(0, 2)]
    positions = rng.sample(range(2 + len(extras)), 2)
    if scenario in ("suggestion", "correction", "reference"):
        positions.sort()
    acknowledgments = rng.sample(["Got it.", "Understood.", "Thanks for sharing.", "Good to know.",
                                  "Okay.", "Thanks for the detail."], 2)
    for _ in range(2):
        if scenario == "preference":
            turns = [f"My favorite color is {color}.",
                     f"{friend} likes {second_color} best."]
            parts = [_answer(color, "Your favorite color is {}", "You like {} best")]
        elif scenario == "correction":
            turns = [f"My {event} is on {day}.",
                     f"Change of plans. My {event} moved to {next_day}."]
            if original:
                parts = [_answer(day, "It was on {}", f"Your {event} was originally scheduled for {{}}")]
            else:
                parts = [_answer(next_day, "It is on {}", f"Your {event} is on {{}}", f"Your {event} is now on {{}}")]
        elif scenario == "suggestion":
            turns = [("Suggest a city for the first stop of my trip.", f"I suggest {city}."),
                     ("And for the second stop?", f"I recommend {destination}.")]
            ordinal = "first" if first_stop else "second"
            parts = [_answer(city if first_stop else destination, "I recommended {}", "I suggested {}",
                             f"The {ordinal} stop was {{}}")]
        elif scenario == "missing":
            turns = [f"{friend} lives in {city}.",
                     f"{other} visited {destination} last year."]
            if target == friend:
                parts = [_answer(city, target + " lives in {}")]
            else:
                parts = [_answer("Unknown", "You didn't say", "You didn't tell me",
                                 "I don't know", "You didn't say where " + target + " lives")]
        elif scenario == "two_details":
            turns = [f"My dog is named {dog} and is {age} years old.",
                     f"My cat is named {cat} and is {other_age} years old."]
            name, years = (dog, age) if pet == "dog" else (cat, other_age)
            parts = [_answer(name, f"Your {pet}'s name is {{}}", f"Your {pet} is named {{}}"),
                     _answer(str(years), "{} years old", "is {} years old", f"{name} is {{}} years old")]
        else:
            turns = [f"{friend} lives in {city} and {other} lives in {destination}.",
                     f"{friend} is my cousin and {other} is my neighbor."]
            person, place = (friend, city) if relative == "cousin" else (other, destination)
            parts = [_answer(place, f"Your {relative} lives in {{}}", person + " lives in {}")]
        core = tuple(sorted(turns))
        if scenario != "suggestion":
            turns = list(zip(turns, acknowledgments))
        history = list(extras)
        for index, turn in sorted(zip(positions, turns)):
            history.insert(index, turn)
        yield core, _example(scenario, history, question, *parts)
        color, second_color = second_color, color
        day, next_day = next_day, day
        dog, cat, age, other_age = cat, dog, other_age, age
        if scenario == "missing":
            friend, other = other, friend
        else:
            city, destination = destination, city


def add_dialogues(splits, seed, names, cities):
    rng = random.Random(f"dialogues-{seed}")
    seen = set()
    owners = {}
    for split in ("validation", "test", "train"):
        for scenario in ("preference", "correction", "suggestion", "missing", "two_details", "reference"):
            for _ in range(250 if split == "train" else 25):
                while True:
                    scenes, pair = zip(*_dialogues(rng, scenario, names, cities))
                    keys = {tuple(sorted(row["context"].split("\n\n"))) for row in pair}
                    # A different acknowledgment or side topic should not put
                    # the same underlying exchange into another split.
                    if any(owners.get(key, split) != split for key in scenes):
                        continue
                    if seen.isdisjoint(keys):
                        seen.update(keys)
                        owners.update(dict.fromkeys(scenes, split))
                        splits[split].extend(pair)
                        break
