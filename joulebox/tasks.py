"""A fixed task set with mechanical grading, and the reasons it looks the way it does.

INVENTED INSTANCES. Every number and name here was made up. A model that has memorised a public
benchmark answers it from recall, which costs almost no tokens and therefore almost no energy, and
the leaderboard would then be ranking how much of the test set each model swallowed during
training. Invented instances do not prevent that entirely, but nothing here can be looked up.

MECHANICAL GRADING, NEVER A MODEL. A judge model would double the energy being measured and would
itself have to be measured. Worse, a grader that is generous costs nothing to run and inflates
every score, and the generosity is invisible. So every task has one exact answer and a checker
that extracts it.

ANSWERS ARE SHORT AND THE REASONING IS NOT FORBIDDEN. Telling a model to answer with a bare number
would measure instruction-following as much as capability, and models differ wildly in how well
they obey that. They may think as long as they like; the checker reads the last answer-shaped
thing in the output. Thinking longer costs energy, which is the point of the measurement: a model
that needs four hundred tokens of reasoning to get there really did spend that energy.

WHY DIFFICULTY IS SPREAD. If every task is easy, every model scores 40/40 and the ranking is
purely speed. If every task is hard, small models score zero and joules-per-correct-answer is
undefined for them. The set is built so a small model gets some and a large one gets more, which
is the only arrangement where the metric distinguishes anything.
"""

from __future__ import annotations

import dataclasses
import re

ARITHMETIC = "arithmetic"
COUNTING = "counting"
SEQUENCE = "sequence"
STRINGS = "strings"
REASONING = "reasoning"
CATEGORIES = (ARITHMETIC, COUNTING, SEQUENCE, STRINGS, REASONING)


@dataclasses.dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    answer: str
    # Other renderings of the same answer that are equally correct. "1,024" and "1024" are the
    # same number, and a grader that says otherwise is measuring formatting.
    also: tuple = ()

    def accepted(self) -> tuple:
        return (self.answer,) + self.also


def normalise(text: str) -> str:
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("**", " ").replace("`", " ").replace("$", " ").replace("*", " ")
    text = text.replace(",", "")
    return " ".join(text.split()).strip().lower()


# The last thing in the output that looks like an answer. Anchored to the END because a model that
# reasons aloud states wrong intermediate values on the way, and taking the first match would score
# its working rather than its conclusion.
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z-]*")


def extract(text: str, answer: str) -> str | None:
    """Pull the candidate answer out of a model's output.

    The shape of the expected answer decides how to read the output, which is the honest way round:
    a checker that guessed the shape would sometimes read a number out of a word answer.
    """
    body = normalise(text)
    if not body:
        return None
    shape = _NUMBER if _NUMBER.fullmatch(normalise(answer)) else _WORD
    found = shape.findall(body)
    return found[-1] if found else None


# How much of the end of an answer counts as the conclusion. Wide enough that a model which states
# the answer and then adds a clause ("There are 16 characters in 'Aldgate corridor', including the
# space.") is still credited, narrow enough that a number written once in the middle of a page of
# working is not.
TAIL = 200


def check(text: str, task: Task) -> bool:
    """Correct if the answer appears in the CONCLUSION, not merely somewhere in the working.

    This originally accepted the answer appearing ANYWHERE in the output, which is a much more
    generous claim than it looks, and it credited models for answers they never gave. Measured on
    the recorded runs: `qwen3.5:9b` hit the 512-token cap on 15 of 120 attempts and was marked
    correct on 12 of them. Cut off mid-reasoning, it had written the right number somewhere in its
    working and run out of tokens without concluding. The leniency only rewarded models that write
    a lot, and how much a model writes is precisely what this project is trying to price.

    THE CONCLUSION IS THE END OF THE REPLY. That is the whole rule, and a more clever one was tried
    and abandoned. Anchoring to an explicit marker instead looked more principled and was much
    worse: real replies put the marker before the words rather than the number, as in
    "**Answer:** There are **3,288** jars in 137 crates", or state the result with no marker at
    all, as in "The number 4 appears **3** times." Marker-anchoring rejected around a hundred
    plainly correct answers across the four models. That was found by READING them, not by watching
    the totals move, which is the only way to tell a stricter grader from a wrong one.
    """
    body = normalise(text)
    if not body:
        return False
    for accepted in task.accepted():
        target = normalise(accepted)
        pattern = r"(?<![\w.])" + re.escape(target) + r"(?![\w])"
        if re.search(pattern, body[-TAIL:]):
            return True
        # A marker is still accepted wherever it sits, for a reply whose postscript runs past the
        # tail.
        for marker in re.finditer(r"(?:answer|result|total|equals)\s*(?:is|:|=)\s*", body):
            if re.match(pattern, body[marker.end():]):
                return True
    return False


TASKS: tuple = (
    # --- arithmetic: mechanical, and the answers are not round --------------------------------
    Task("a1", ARITHMETIC, "What is 4817 plus 2695? Give the number.", "7512"),
    Task("a2", ARITHMETIC, "What is 903 multiplied by 47? Give the number.", "42441"),
    Task("a3", ARITHMETIC, "What is 15832 minus 9147? Give the number.", "6685"),
    Task("a4", ARITHMETIC, "What is 8464 divided by 16? Give the number.", "529"),
    Task("a5", ARITHMETIC, "What is 27 squared plus 13 squared? Give the number.", "898"),
    Task("a6", ARITHMETIC, "A crate holds 24 jars. How many jars are in 137 crates?", "3288"),
    Task("a7", ARITHMETIC, "What is 6 percent of 4550? Give the number.", "273"),
    Task("a8", ARITHMETIC, "What is the remainder when 8471 is divided by 37?", "35"),

    # --- counting: needs the model to actually look at the string ------------------------------
    Task("c1", COUNTING, "How many times does the letter r appear in "
         "'perpendicular corridor barrier'? Give the number.", "8"),
    Task("c2", COUNTING, "How many words are in this sentence: "
         "'the kiln at Cransley was fired twice before the inspection'? Give the number.", "10"),
    Task("c3", COUNTING, "How many letters are in the word 'unencumbered'? Give the number.", "12"),
    Task("c4", COUNTING, "How many vowels (a, e, i, o, u) are in 'Ravensworth'? Give the number.",
         "3"),
    Task("c5", COUNTING, "How many even numbers are in this list: "
         "18, 7, 44, 91, 60, 33, 12, 5, 26? Give the number.", "5"),
    Task("c6", COUNTING, "How many distinct letters are in the word 'bookkeeper'? "
         "Give the number.", "6"),
    Task("c7", COUNTING, "In the list 4, 9, 4, 2, 9, 4, 7, how many times does 4 appear?", "3"),
    Task("c8", COUNTING, "How many characters, including spaces, are in 'Aldgate corridor'?",
         "16"),

    # --- sequences ------------------------------------------------------------------------------
    Task("s1", SEQUENCE, "What is the next number: 3, 7, 15, 31, 63, ?", "127"),
    Task("s2", SEQUENCE, "What is the next number: 2, 6, 12, 20, 30, ?", "42"),
    Task("s3", SEQUENCE, "What is the next number: 100, 91, 83, 76, 70, ?", "65"),
    Task("s4", SEQUENCE, "What is the 8th number in this sequence: 1, 1, 2, 3, 5, 8, ...?", "21"),
    Task("s5", SEQUENCE, "What is the missing number: 5, 11, 23, ?, 95", "47"),
    Task("s6", SEQUENCE, "What is the next number: 1, 4, 9, 16, 25, ?", "36"),
    Task("s7", SEQUENCE, "What is the next number: 2, 3, 5, 7, 11, 13, ?", "17"),
    Task("s8", SEQUENCE, "What comes next: 81, 27, 9, 3, ?", "1"),

    # --- strings ---------------------------------------------------------------------------------
    Task("t1", STRINGS, "What is the word 'Wrenfield' spelled backwards? Give the word.",
         "dleifnerw"),
    Task("t2", STRINGS, "What is the 5th letter of the word 'Petrossian'?", "o"),
    Task("t3", STRINGS, "Which of these words is longest: kiln, corridor, vault, plate? "
         "Give the word.", "corridor"),
    Task("t4", STRINGS, "What is the first letter of the last word in "
         "'the audit was signed by Halloway'?", "h"),
    Task("t5", STRINGS, "Sort these words alphabetically and give the FIRST one: "
         "wrenfield, aldgate, merrick, cordell.", "aldgate"),
    Task("t6", STRINGS, "Sort these words alphabetically and give the LAST one: "
         "wrenfield, aldgate, merrick, cordell.", "wrenfield"),
    Task("t7", STRINGS, "How many letters does 'Skelbrooke' have that are not 'e'? "
         "Give the number.", "8"),
    Task("t8", STRINGS, "What is the last letter of the alphabetically first word among "
         "'thornwood', 'batch', 'plate'?", "h"),

    # --- reasoning: multi-step, still exactly checkable --------------------------------------------
    Task("r1", REASONING, "A pump runs 3 hours a day for 12 days, then 5 hours a day for 8 days. "
         "How many hours in total?", "76"),
    Task("r2", REASONING, "There are 9 vaults. Each holds 14 plates except one, which holds 6. "
         "How many plates in total?", "118"),
    Task("r3", REASONING, "A transfer takes 143 seconds. How many complete transfers fit in "
         "one hour? Give the number.", "25"),
    Task("r4", REASONING, "If every third plate is inspected and there are 260 plates, how many "
         "are inspected? Give the number.", "86"),
    Task("r5", REASONING, "A batch of 3412 units is split into groups of 40. How many full "
         "groups, and ignore the remainder. Give the number.", "85"),
    Task("r6", REASONING, "Two corridors are 218 and 143 metres. A third is as long as both "
         "together minus 61 metres. How long is the third?", "300"),
    Task("r7", REASONING, "A reactor at 47 megawatts runs for 6 hours. How many megawatt-hours?",
         "282"),
    Task("r8", REASONING, "Of 812 households, 3 in 4 responded. How many responded?", "609"),
)

BY_ID = {task.id: task for task in TASKS}


def by_category() -> dict:
    out = {name: [] for name in CATEGORIES}
    for task in TASKS:
        out[task.category].append(task)
    return out


class GraderBroken(RuntimeError):
    pass


def self_check() -> None:
    """The grader must find every task's own answer, and must reject a wrong one.

    A checker that cannot recognise the reference answer scores every model as having failed, and
    the result is a leaderboard of zeroes that reads like a finding. The negative half matters
    just as much: a checker that accepts anything makes every model perfect and ranks on speed.
    """
    missed = []
    for task in TASKS:
        for rendering in (task.answer, f"The answer is {task.answer}.",
                          f"After working it through, the result is {task.answer}",
                          f"...\n\n**{task.answer}**"):
            if not check(rendering, task):
                missed.append((task.id, rendering))
    if missed:
        raise GraderBroken(f"the grader does not recognise its own answers: {missed[:6]}")

    accepted_wrong = []
    for task in TASKS:
        wrong = "banana" if not _NUMBER.fullmatch(normalise(task.answer)) else \
            str(int(float(normalise(task.answer))) + 1)
        if check(f"The answer is {wrong}.", task):
            accepted_wrong.append((task.id, wrong))
    if accepted_wrong:
        raise GraderBroken(f"the grader accepts wrong answers: {accepted_wrong[:6]}")

    empty = [task.id for task in TASKS if check("", task)]
    if empty:
        raise GraderBroken(f"the grader counts an empty answer as correct: {empty[:6]}")
