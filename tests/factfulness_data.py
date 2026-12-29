"""Offline factfulness prompts. Each fact has a completion and a chat question."""
from dataclasses import dataclass

from other.generate_rlvr_dataset import additional_facts, facts


@dataclass(frozen=True)
class Case:
    category: str
    completion: str
    question: str
    answers: tuple[str, ...]
    # Sentence forms accepted in addition to the bare answer.
    forms: tuple[str, ...] = ()


# https://en.wikipedia.org/wiki/List_of_capitals_in_the_United_States
STATE_CAPITALS = """
Alabama|Montgomery
Alaska|Juneau
Arizona|Phoenix
Arkansas|Little Rock
California|Sacramento
Colorado|Denver
Connecticut|Hartford
Delaware|Dover
Florida|Tallahassee
Georgia|Atlanta
Hawaii|Honolulu
Idaho|Boise
Illinois|Springfield
Indiana|Indianapolis
Iowa|Des Moines
Kansas|Topeka
Kentucky|Frankfort
Louisiana|Baton Rouge
Maine|Augusta
Maryland|Annapolis
Massachusetts|Boston
Michigan|Lansing
Minnesota|Saint Paul|St. Paul|St Paul
Mississippi|Jackson
Missouri|Jefferson City
Montana|Helena
Nebraska|Lincoln
Nevada|Carson City
New Hampshire|Concord
New Jersey|Trenton
New Mexico|Santa Fe
New York|Albany
North Carolina|Raleigh
North Dakota|Bismarck
Ohio|Columbus
Oklahoma|Oklahoma City
Oregon|Salem
Pennsylvania|Harrisburg
Rhode Island|Providence
South Carolina|Columbia
South Dakota|Pierre
Tennessee|Nashville
Texas|Austin
Utah|Salt Lake City
Vermont|Montpelier
Virginia|Richmond
Washington|Olympia
West Virginia|Charleston
Wisconsin|Madison
Wyoming|Cheyenne
"""

# https://www.nist.gov/pml/special-publication-330/sp-330-section-2
UNITS = """
length|metre|meter
mass|kilogram
time|second
electric current|ampere
thermodynamic temperature|kelvin
amount of substance|mole
luminous intensity|candela
frequency|hertz
force|newton
pressure|pascal
energy|joule
power|watt
electric charge|coulomb
electric potential difference|volt
capacitance|farad
electrical resistance|ohm
electrical conductance|siemens
magnetic flux|weber
magnetic flux density|tesla
inductance|henry
luminous flux|lumen
illuminance|lux
absorbed dose|gray
catalytic activity|katal
"""

# https://science.nasa.gov/solar-system/planets/
# https://science.nasa.gov/solar-system/moons/
ASTRONOMY = """
closest planet to the Sun|Mercury
second planet from the Sun|Venus
third planet from the Sun|Earth
fourth planet from the Sun|Mars
fifth planet from the Sun|Jupiter
sixth planet from the Sun|Saturn
seventh planet from the Sun|Uranus
eighth planet from the Sun|Neptune
largest planet in the solar system|Jupiter
smallest planet in the solar system|Mercury
hottest planet in the solar system|Venus
planet known as the Red Planet|Mars
planet with the Great Red Spot|Jupiter
largest moon of Jupiter|Ganymede
largest moon of Saturn|Titan
largest moon of Neptune|Triton
largest moon of Uranus|Titania
larger of the two moons of Mars|Phobos
smaller of the two moons of Mars|Deimos
largest moon of Pluto|Charon
galaxy containing our solar system|Milky Way|the Milky Way
star at the center of the solar system|Sun|the Sun
"""

GENERAL = """
number of sides of a triangle|three|3
number of sides of a pentagon|five|5
number of sides of a hexagon|six|6
number of sides of an octagon|eight|8
number of faces of a cube|six|6
number of degrees in a right angle|ninety|90
number of days in a leap year|366
number of months in a year|twelve|12
number of minutes in an hour|sixty|60
number of hours in a day|twenty-four|24
first month of the Gregorian calendar|January
last month of the Gregorian calendar|December
day of the week after Wednesday|Thursday
day of the week before Monday|Sunday
first letter of the Greek alphabet|alpha
last letter of the Greek alphabet|omega
largest ocean on Earth|Pacific Ocean|the Pacific Ocean|Pacific|the Pacific
highest mountain on Earth above sea level|Mount Everest|Everest|Mt. Everest
largest continent by area|Asia
largest country by area|Russia|the Russian Federation
largest living land animal|African bush elephant|African savanna elephant|African elephant
largest living mammal|blue whale|the blue whale
chemical formula for water|H2O
chemical formula for carbon dioxide|CO2
"""


def description(category, subject, answers):
    stem = f"The {subject} is"
    forms = [stem + " {}", "{} is the " + subject]
    if category == "states":
        state = subject.split("state of ")[1]
        forms.extend(["{} is the capital of " + state, "The capital of " + state + " is {}"])
    if category == "capitals":
        forms.append("{} is the " + subject.replace("capital of", "capital city of"))
    if category == "units":
        forms.extend([stem + " the {}", "the {} is the " + subject])
        answers = answers + ["the " + answer for answer in answers]
    return Case(category, stem, f"What is the {subject}?", tuple(answers), tuple(forms))


def expanded_cases(opposites, excluded=()):
    for row in [*facts(), *additional_facts()]:
        if row["instruction"] in excluded:
            continue
        question = row["instruction"].split("?")[0] + "?"
        answers = tuple(row["answers"])
        task = row["task"]
        if task == "geography":
            country = question.removeprefix("What is the capital of ")[:-1]
            if country == "Georgia":
                country = "the country of Georgia"
            yield description("capitals", f"capital of {country}", answers)
            city = answers[0]
            name = country.removeprefix("the country of ").removeprefix("the ")
            # Skip trivial reversals such as Mexico City -> Mexico.
            if name.casefold() not in city.casefold():
                stem = f"{city} is the capital of"
                yield Case("countries", stem, f"Which country is {city} the capital of?",
                           (name, country) if country.startswith("the ") else (name,),
                           (stem + " {}", city + " is the capital city of {}", "{}'s capital is " + city))
        elif task == "chemistry":
            element = question.removeprefix("What is the atomic number of ")[:-1]
            yield description(task, f"atomic number of {element}", answers)
        elif task == "literature":
            book = question.removeprefix("Who wrote the book ")[:-1]
            yield Case(task, f"{book} was written by", question, answers,
                       (book + " was written by {}", "{} wrote " + book, "{} wrote the book " + book,
                        "The author of " + book + " is {}"))
        elif task == "history":
            # Q/A completion avoids guessing the verb tense of each historical event.
            yield Case(task, f"Question: {question}\nAnswer:", question, answers)
        else:
            raise ValueError(f"Unknown fact category {task}")

    for category, table in (("states", STATE_CAPITALS), ("units", UNITS),
                            ("astronomy", ASTRONOMY), ("general", GENERAL)):
        for line in table.strip().splitlines():
            subject, *answers = line.split("|")
            if category == "states":
                subject = "capital of the US state of " + subject
            elif category == "units":
                subject = "SI unit of " + subject
            yield description(category, subject, answers)

    for variation, expected in zip(opposites["variations"], opposites["responses"]):
        answers = expected if isinstance(expected, list) else [expected]
        yield description("opposites", "opposite of " + variation.split(",")[0], answers)
