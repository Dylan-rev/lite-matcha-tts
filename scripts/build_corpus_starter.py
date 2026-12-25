#!/usr/bin/env python3
"""Build the curated starter distillation corpus."""

from __future__ import annotations

from pathlib import Path

WORDS = """
hello world speech pronunciation language teacher student morning evening beautiful
computer telephone question answer please thank morning afternoon night today tomorrow
yesterday family friend school classroom library homework lesson practice listen speak
read write repeat slowly clearly english word sentence vowel consonant stress syllable
ship sheep chip cheap bit beat sit seat fill feel pull pool full fool look luke
live leave rid read rid reed slip sleep grin green hill heel mill meal
bit bid bet bad bat but boot bought boat
through thorough thought though tough cough dough
comfortable vegetable chocolate wednesday february library
schedule pronunciation colonel choir island aisle
enough though thought through throughout
record present object subject contract refuse
lead read wind tear bass bow
desert dessert affect effect accept except
advice advise practice practise
quiet quite quote
weather whether
their there they're
your you're
its it's
to too two
for four
one won
right write
know no
pair pear
plain plane
flower flour
weak week
meet meat
sea see
son sun
night knight
hour our
which witch
break brake
cell sell
male mail
peace piece
principal principle
stationary stationery
capital capitol
complement compliment
ensure insure
allusion illusion
than then
lose loose
choose chose
whose who's
breath breathe
cloth clothes
close closed
use used
house houses
mouse mice
child children
man men
woman women
foot feet
tooth teeth
goose geese
person people
analysis analyses
criterion criteria
phenomenon phenomena
data datum
medium media
focus foci
radius radii
alumnus alumni
apple banana orange grape lemon peach pear melon berry cherry mango
bread rice noodle soup salad cheese butter sugar salt pepper sauce
water juice coffee tea milk honey yogurt
breakfast lunch dinner snack meal kitchen restaurant menu bill tip
table chair window door wall floor ceiling light lamp clock mirror
shirt coat jacket dress skirt shoe sock hat scarf glove pocket
red blue green yellow black white brown pink purple orange gray
one two three four five six seven eight nine ten
eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty
thirty forty fifty sixty seventy eighty ninety hundred thousand million
first second third fourth fifth sixth seventh eighth ninth tenth
monday tuesday wednesday thursday friday saturday sunday
january february march april may june july august september october november december
spring summer autumn winter season holiday weekend weekday
north south east west left right up down near far
city town village street road bridge station airport hotel ticket passport
bus train taxi subway bicycle car plane ship boat
doctor nurse hospital medicine health fever cough headache
happy sad angry tired hungry thirsty busy free ready sorry
big small long short tall high low fast slow early late
hot cold warm cool dry wet clean dirty new old young
open close start stop begin finish continue wait hurry
come go walk run jump sit stand sleep wake
buy sell pay cost spend save borrow lend
help ask answer tell say talk call visit meet
learn study teach explain understand remember forget
science math history geography biology chemistry physics music art sport
exam test quiz grade score pass fail review note page chapter
zero point percent degree meter kilometer gram kilogram liter
dollar cent euro pound yen
mr mrs ms dr prof
am pm ok
""".split()

TRICKY = [
    "comfortable",
    "vegetable",
    "chocolate",
    "wednesday",
    "february",
    "library",
    "schedule",
    "pronunciation",
    "colonel",
    "choir",
    "island",
    "aisle",
    "thorough",
    "thought",
    "through",
    "though",
    "tough",
    "enough",
    "cough",
    "dough",
    "knight",
    "psychology",
    "receipt",
    "subtle",
    "debt",
    "doubt",
    "castle",
    "listen",
    "often",
    "soften",
    "mortgage",
    "salmon",
    "almond",
    "ballet",
    "bouquet",
    "genre",
    "queue",
    "suite",
    "yacht",
    "gauge",
    "height",
    "weight",
    "friend",
    "said",
    "says",
    "again",
    "against",
    "been",
    "busy",
    "business",
    "minute",
    "women",
    "pretty",
    " England".strip(),
    "america",
    "europe",
    "asia",
    "australia",
    "canada",
    "measure",
    "treasure",
    "pleasure",
    "vision",
    "decision",
    "television",
    "usual",
    "usually",
    "azure",
    "garage",
    "mirage",
    "beige",
    "rouge",
]

MINIMAL_SENTENCES = [
    "The ship is near the sheep.",
    "Please sit in this seat.",
    "I feel the fill of the cup.",
    "Look at Luke by the pool.",
    "Did you see the sea?",
    "I ate a piece of pizza in peace.",
    "Write the right word on the right.",
    "I know there is no time.",
    "Their car is over there.",
    "You're holding your ticket.",
    "It's important to check its battery.",
    "I want two cups, too.",
    "We meet at four for tea.",
    "The weather will decide whether we go.",
    "Please do not lose the loose page.",
    "Choose the shoes you chose yesterday.",
    "Take a breath, then breathe slowly.",
    "The desert is dry, but the dessert is sweet.",
    "Please accept the gift except the broken box.",
    "This is the principal rule of the school.",
    "The stationary bike is not stationery.",
    "Can you hear the weak signal this week?",
    "The male bird sent a mail.",
    "I need a break, not a brake.",
    "The knight arrived at night.",
    "Which witch wrote the question?",
    "Our hour starts now.",
    "The flower is not flour.",
    "I read the red book yesterday.",
    "Please close the clothes closet.",
]

GREETINGS = [
    "Hello.",
    "Hi, how are you?",
    "Good morning.",
    "Good afternoon.",
    "Good evening.",
    "Good night.",
    "Nice to meet you.",
    "How do you do?",
    "Welcome to our class.",
    "See you tomorrow.",
    "Have a nice day.",
    "Take care.",
    "Thank you very much.",
    "Thanks a lot.",
    "You're welcome.",
    "Excuse me.",
    "I'm sorry.",
    "No problem.",
    "Of course.",
    "Sure, no worries.",
    "Please come in.",
    "After you.",
    "Have a good weekend.",
    "Happy birthday.",
    "Congratulations.",
    "Good luck on your exam.",
    "How was your day?",
    "Long time no see.",
    "What a pleasant surprise.",
    "It's good to see you again.",
]

QUESTIONS = [
    "What is your name?",
    "Where are you from?",
    "How old are you?",
    "What time is it?",
    "Where is the train station?",
    "How much does this cost?",
    "Can you help me, please?",
    "Could you speak more slowly?",
    "Would you like some tea?",
    "Do you understand the question?",
    "May I ask a question?",
    "Is this seat taken?",
    "Which bus goes downtown?",
    "When does the class start?",
    "Why is the door closed?",
    "Who is your English teacher?",
    "Whose notebook is this?",
    "How do you pronounce this word?",
    "What does this sentence mean?",
    "Are you ready to begin?",
    "Did you finish your homework?",
    "Have you ever been to London?",
    "Will it rain tomorrow?",
    "Shall we start the lesson?",
    "Can I borrow your pen?",
    "Could you repeat that, please?",
    "Would you mind opening the window?",
    "Do you have a reservation?",
    "Is breakfast included?",
    "Where can I buy a ticket?",
]

REQUESTS = [
    "Please read this sentence clearly.",
    "Please listen and repeat after me.",
    "Please write your answer on the paper.",
    "Please open your book to page ten.",
    "Please close the door quietly.",
    "Please wait for me at the gate.",
    "Please call me this evening.",
    "Please send the file today.",
    "Please speak a little louder.",
    "Please sit down and relax.",
    "Could you pass the salt, please?",
    "Could you turn on the light?",
    "Could you check the schedule?",
    "Would you please sign here?",
    "Would you like to try again?",
    "Let me help you with that.",
    "Let us practice the new words.",
    "Don't forget your umbrella.",
    "Be careful on the stairs.",
    "Keep going, you are doing well.",
]

CLASSROOM = [
    "Open your books to chapter three.",
    "Today we will study English pronunciation.",
    "Listen carefully to the vowel sounds.",
    "Pay attention to word stress.",
    "This syllable is stressed.",
    "The second syllable is unstressed.",
    "Please underline the key words.",
    "Work with a partner for five minutes.",
    "Raise your hand if you have a question.",
    "The exam will cover units one to four.",
    "Review your notes before the quiz.",
    "Submit the homework by Friday.",
    "The library closes at six.",
    "Please cite your sources.",
    "Write a short paragraph about your weekend.",
    "Compare the two sentences.",
    "Find the main idea of the passage.",
    "The lecture starts at nine fifteen.",
    "Office hours are on Tuesday afternoon.",
    "Please bring a dictionary to class.",
    "We will practice minimal pairs today.",
    "Say the word ship, then say sheep.",
    "Notice the difference between bit and beat.",
    "The word comfortable has three syllables.",
    "Schedule can be pronounced in two ways.",
    "Pronunciation is harder than the spelling looks.",
    "Read the sentence with natural rhythm.",
    "Pause briefly at the comma.",
    "Let your voice fall at the end of the statement.",
    "Raise your intonation for a yes-no question.",
]

TRAVEL = [
    "I would like a window seat, please.",
    "Where is the boarding gate?",
    "My flight leaves at seven thirty.",
    "The train is delayed by ten minutes.",
    "How long does the trip take?",
    "I need a taxi to the hotel.",
    "Please take me to the city center.",
    "Is this the bus to the museum?",
    "I have a reservation under Chen.",
    "Could I have a late checkout?",
    "The room key does not work.",
    "Where can I exchange money?",
    "I lost my passport.",
    "Please call the front desk.",
    "What time does breakfast start?",
    "The museum is closed on Monday.",
    "Turn left at the second traffic light.",
    "Go straight for two blocks.",
    "The station is across from the bank.",
    "Keep your ticket until the end of the journey.",
    "We arrived in the evening.",
    "The weather is pleasant today.",
    "It is windy near the coast.",
    "Bring a jacket because it may rain.",
    "The map is in my bag.",
]

DAILY = [
    "I usually wake up at six thirty.",
    "I brush my teeth after breakfast.",
    "She drinks a glass of water every morning.",
    "He walks to school with his sister.",
    "We have lunch at noon.",
    "They cook dinner together on Sunday.",
    "I need to buy milk and bread.",
    "The supermarket is next to the park.",
    "Please turn off the lights when you leave.",
    "The phone is ringing.",
    "I left my keys on the table.",
    "Can you water the plants?",
    "The children are playing outside.",
    "It is time to go home.",
    "I am tired after a long day.",
    "Let's take a short break.",
    "The coffee is still hot.",
    "This soup needs a little salt.",
    "I prefer tea to coffee.",
    "The movie starts at eight.",
    "We watched the news after dinner.",
    "Please charge the phone overnight.",
    "The battery is almost empty.",
    "I will call you when I arrive.",
    "See you at the usual place.",
    "The package arrived this afternoon.",
    "Don't be late for the meeting.",
    "The meeting was moved to Thursday.",
    "I finished the report yesterday.",
    "She works from home on Friday.",
]

NUMBERS = [
    "I have three apples.",
    "There are twelve months in a year.",
    "The answer is forty two.",
    "Please call extension two zero five.",
    "The temperature is twenty three degrees.",
    "It costs fifteen dollars and fifty cents.",
    "The train leaves at six fifteen.",
    "Class begins at nine o'clock.",
    "The meeting is at half past two.",
    "I was born on May fifth.",
    "Today is December twenty fifth.",
    "The year is twenty twenty six.",
    "Room two hundred and four is upstairs.",
    "Take bus number seventeen.",
    "The score was three to one.",
    "Add seven and eight.",
    "Subtract five from twenty.",
    "Ten percent of eighty is eight.",
    "The box weighs two kilograms.",
    "The river is thirty meters wide.",
    "Zero, one, two, three, four, five.",
    "Count from ten down to one.",
    "The first prize goes to Anna.",
    "This is my second visit.",
    "He finished in third place.",
    "Open the book to page twenty one.",
    "Chapter four starts on page ninety.",
    "The flight number is A twelve.",
    "Dial nine one one in an emergency.",
    "My phone number ends with six eight.",
]

ABBREV = [
    "Mr. Smith arrived early.",
    "Mrs. Lee is our math teacher.",
    "Ms. Brown will join the meeting.",
    "Dr. Chen works at the city hospital.",
    "Prof. Adams teaches history.",
    "The shop opens at nine a.m.",
    "The library closes at eight p.m.",
    "Please RSVP by Friday.",
    "The U.S. dollar is widely used.",
    "She lives in Washington, D.C.",
    "Mix the flour, etc.",
    "The flight, i.e. the morning one, was delayed.",
    "Bring a pen, e.g. a blue one.",
    "The package weighs approx. two kilos.",
    "Meet me at St. Mark's Square.",
    "He moved to Mt. Vernon last year.",
    "The office is on Fifth Ave.",
    "Turn onto Oak Rd. after the bridge.",
    "The company is called Northwind Ltd.",
    "Please see Fig. two on the next page.",
]

TEMPLATES = [
    "Please say the word {word} clearly.",
    "Can you pronounce {word}?",
    "The word {word} is useful in daily English.",
    "I heard {word} in the conversation.",
    "Let's practice {word} together.",
    "Write a sentence with {word}.",
    "Repeat {word} two times.",
    "Is {word} a noun or a verb?",
    "Stress the first syllable of {word}.",
    "Listen carefully to {word}.",
]


def _clean_word(word: str) -> str:
    return word.strip().lower()


def build_lines() -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        text = " ".join(text.strip().split())
        if not text:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        lines.append(text)

    for word in WORDS + TRICKY:
        w = _clean_word(word)
        if w:
            add(w)
            add(w.capitalize() + ".")

    for group in (
        MINIMAL_SENTENCES,
        GREETINGS,
        QUESTIONS,
        REQUESTS,
        CLASSROOM,
        TRAVEL,
        DAILY,
        NUMBERS,
        ABBREV,
    ):
        for item in group:
            add(item)

    vocab = []
    for word in WORDS + TRICKY:
        w = _clean_word(word)
        if w.isalpha() and len(w) > 2:
            vocab.append(w)
    # Stable unique vocab
    uniq_vocab = []
    seen_v = set()
    for w in vocab:
        if w not in seen_v:
            seen_v.add(w)
            uniq_vocab.append(w)

    for i, word in enumerate(uniq_vocab):
        tmpl = TEMPLATES[i % len(TEMPLATES)]
        add(tmpl.format(word=word))
        add(f"Please spell {word}.")
        if len(lines) >= 1400:
            break

    extras = [
        "The quick brown fox jumps over the lazy dog.",
        "Pack my box with five dozen liquor jugs.",
        "How vexingly quick daft zebras jump.",
        "Sphinx of black quartz, judge my vow.",
        "Amazingly few discotheques provide jukeboxes.",
        "The five boxing wizards jump quickly.",
        "Jackdaws love my big sphinx of quartz.",
        "We promptly judged antique ivory buckles for the next prize.",
        "A quick movement of the enemy will jeopardize six gunboats.",
        "All questions asked by five watched experts amaze the judge.",
    ]
    for item in extras:
        add(item)

    # More natural spoken variants to exceed 1000 unique lines if needed.
    subjects = ["I", "You", "We", "They", "She", "He"]
    verbs = ["need", "want", "like", "have", "see", "find", "keep", "bring"]
    objects = ["a ticket", "some water", "the schedule", "my notebook", "a quiet room", "the last bus"]
    for s in subjects:
        for v in verbs:
            for o in objects:
                add(f"{s} {v} {o}.")
                add(f"Do {s.lower()} {v} {o}?")
                if len(lines) >= 1200:
                    return lines
    return lines


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "corpus_starter.txt"
    lines = build_lines()
    if len(lines) < 1000:
        raise SystemExit(f"Corpus too small: {len(lines)}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} lines to {out}")


if __name__ == "__main__":
    main()
