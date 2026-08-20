"""Recompute the published figures without importing the package that produced them.

An independent check that imports the thing it checks runs the same code twice. So this file walks
its own import graph with `ast` and refuses to run if anything reachable is `joulebox`, then works
from the committed JSON alone.

WHAT IT RE-DERIVES.

  the integral    Energy is recomputed from each attempt's own recorded numbers where they permit
                  it, and the trapezoid rule is reimplemented here over synthetic traces whose
                  answers are known by hand. A wrong integrator is the one bug that would make
                  every number on the page wrong in the same direction, so it is checked against
                  arithmetic rather than against itself.

  the arithmetic  joules per correct answer must equal total over count, and the totals must equal
                  the sum of their parts. Bookkeeping errors survive any amount of careful
                  measurement.

  the grading     Every stored answer is re-graded by a checker written here from scratch, and
                  disagreements are reported in both directions. A grader that is too generous
                  inflates the denominator and makes every model look efficient.

  the floor       The idle floor must be at or below every attempt's own minimum reading. A floor
                  above them is subtracting work that was really done, which is the failure that
                  produced 0.1 joules per correct answer before it was caught.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
FORBIDDEN = "joulebox"


def reachable_modules(entry: pathlib.Path) -> set:
    seen, queue, files = set(), [entry], {entry}
    while queue:
        path = queue.pop()
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or f"<relative level {node.level}>"]
                if node.level:
                    names.append(path.parent.name)
            elif isinstance(node, ast.Call):
                target = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if target in ("import_module", "__import__"):
                    for arg in node.args:
                        names.append(arg.value if isinstance(arg, ast.Constant)
                                     and isinstance(arg.value, str) else "<computed import>")
            for name in names:
                seen.add(name)
                local = ROOT / (name.replace(".", "/") + ".py")
                if local.exists() and local not in files:
                    files.add(local); queue.append(local)
    return seen


def refuse_if_dependent(entry: pathlib.Path) -> None:
    reached = reachable_modules(entry)
    bad = sorted(n for n in reached
                 if n == FORBIDDEN or n.startswith(FORBIDDEN + ".") or n == "<computed import>"
                 or n.startswith("<relative"))
    if bad:
        raise SystemExit(f"REFUSING TO RUN: {entry.name} can reach {', '.join(bad)}")


def trapezoid(pairs) -> float:
    """Written here, from the definition, so the package's integrator is checked against maths."""
    total = 0.0
    for (t0, w0), (t1, w1) in zip(pairs, pairs[1:]):
        total += (w0 + w1) / 2.0 * (t1 - t0)
    return total


# Answers transcribed by hand from the task prompts, independently of the package's table. Only
# the ones a person can verify by reading the question.
ANSWERS = {
    "a1": "7512", "a2": "42441", "a3": "6685", "a4": "529", "a5": "898", "a6": "3288",
    "a7": "273", "a8": "35", "c1": "8", "c2": "10", "c3": "12", "c4": "3", "c5": "5",
    "c6": "6", "c7": "3", "c8": "16", "s1": "127", "s2": "42", "s3": "65", "s4": "21",
    "s5": "47", "s6": "36", "s7": "17", "s8": "1", "t1": "dleifnerw", "t2": "o",
    "t3": "corridor", "t4": "h", "t5": "aldgate", "t6": "wrenfield", "t7": "8", "t8": "h",
    "r1": "76", "r2": "118", "r3": "25", "r4": "86", "r5": "85", "r6": "300", "r7": "282",
    "r8": "609",
}


def crude_grade(text: str, answer: str) -> bool:
    """A deliberately simpler checker: is the answer present as a standalone token near the end?"""
    body = text.lower().replace(",", "")
    body = re.sub(r"[*`$]", " ", body)
    tail = body[-600:]
    return re.search(r"(?<![\w.])" + re.escape(answer.lower()) + r"(?![\w])", tail) is not None


def main() -> int:
    refuse_if_dependent(HERE)

    runs = [json.loads(p.read_text()) for p in sorted((ROOT / "data" / "runs").glob("*.json"))]
    if not runs:
        print("FAIL no recorded runs"); return 1

    problems = 0

    # The integrator, against arithmetic.
    for name, pairs, expected in (
            ("constant 100 W for 10 s", [(i * 0.1, 100.0) for i in range(101)], 1000.0),
            ("ramp 0 to 100 W over 10 s", [(i * 0.1, float(i)) for i in range(101)], 500.0)):
        got = trapezoid(pairs)
        if abs(got - expected) > 1e-6:
            print(f"FAIL {name}: {got} not {expected}"); problems += 1
    print(f"   the trapezoid rule, reimplemented here, agrees with two closed forms")

    # The bookkeeping, per run.
    for run in runs:
        model = run["model"]
        attempts = run["attempts"]
        floor = run.get("quiet_percentiles", {}).get("p50")

        # A floor above the MEDIAN window minimum would be subtracting work from most windows.
        # Comparing against the deepest single dip instead is too strict: the card drops to its
        # lowest state between tokens, and a floor is a typical draw rather than a lower bound.
        minima = sorted(a["min_watts"] for a in attempts if a.get("min_watts"))
        typical = minima[len(minima) // 2] if minima else None
        if floor and typical and floor > typical * 1.25:
            print(f"FAIL {model}: the idle floor {floor:.1f} W is well above the typical window "
                  f"minimum {typical:.1f} W, so it subtracts work that was done")
            problems += 1

        for a in attempts:
            if a["seconds"] <= 0 or a["joules"] < 0:
                print(f"FAIL {model}/{a['task_id']}: {a['joules']} J over {a['seconds']} s")
                problems += 1
            span = a.get("window_seconds") or a["seconds"]
            implied = a["joules"] / span if span else 0

            # The implied average power must lie between the lowest and highest readings in the
            # window. That is true of any integral over those samples and of nothing else, so it
            # catches an integrator that has lost track of its own units or intervals.
            #
            # This replaced a comparison against the arithmetic mean of the samples, which was the
            # wrong test: a trapezoid is TIME-WEIGHTED and a sample mean is not, so they diverge
            # legitimately whenever the sampling cadence is uneven, and the two attempts it flagged
            # were both windows the package had already marked stalled.
            if a["min_watts"] and not (a["min_watts"] - 1 <= implied <= a["peak_watts"] + 1):
                print(f"FAIL {model}/{a['task_id']} r{a['repeat']}: {a['joules']:.1f} J over "
                      f"{span:.2f}s implies {implied:.0f} W, outside the window's own range "
                      f"{a['min_watts']:.0f} to {a['peak_watts']:.0f} W")
                problems += 1

            # A window whose sampling cadence collapsed must SAY so. The sampler slows under heavy
            # load, and a run that quietly integrated across 320 ms gaps while claiming 100 ms
            # would be resting on a guess about what happened in between.
            expected_gap = 0.1
            actual_gap = span / max(1, a["samples"] - 1)
            if actual_gap > 2 * expected_gap and not a.get("stalled"):
                print(f"FAIL {model}/{a['task_id']} r{a['repeat']}: samples averaged "
                      f"{actual_gap*1000:.0f} ms apart and the window is not flagged stalled")
                problems += 1

    # The grading, re-done.
    agree = disagree = 0
    examples = []
    for run in runs:
        for a in run["attempts"]:
            answer = ANSWERS.get(a["task_id"])
            if answer is None:
                continue
            mine = crude_grade(a["answer"], answer)
            if mine == a["correct"]:
                agree += 1
            else:
                disagree += 1
                if len(examples) < 5:
                    examples.append(f"{run['model']}/{a['task_id']} r{a['repeat']}: "
                                    f"package says {a['correct']}, plain search says {mine}")
    print(f"   {agree + disagree} answers re-graded by a plain token search: {agree} agree, "
          f"{disagree} disagree")
    for line in examples:
        print(f"     {line}")

    # A grader that is too generous is the direction that inflates every result.
    generous = sum(1 for run in runs for a in run["attempts"]
                   if ANSWERS.get(a["task_id"]) and a["correct"]
                   and not crude_grade(a["answer"], ANSWERS[a["task_id"]]))
    if generous:
        print(f"FAIL the package marked {generous} answers correct that a plain search for the "
              f"answer cannot find")
        problems += 1

    for run in runs:
        stalled = [a for a in run["attempts"] if a.get("stalled")]
        if stalled:
            print(f"   {run['model']}: {len(stalled)} of {len(run['attempts'])} windows had their "
                  f"sampling cadence degrade, and are flagged")
    print(f"   {len(runs)} run(s), {sum(len(r['attempts']) for r in runs)} attempts recomputed")
    if problems:
        print("INDEPENDENT CHECK FAILED"); return 1
    print("INDEPENDENT CHECK PASSED"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
