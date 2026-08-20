"""Turn attempts into joules per correct answer, with the choices that decide the answer stated.

THREE DECISIONS, each of which changes the ranking, so each is made explicitly and both sides are
published.

1. MINIMUM OR MEAN over repeats. The card is shared, and interference only ever ADDS power to a
   window. So the minimum across repeats of a task is the least contaminated estimate of what that
   task costs, and the mean is biased upward by exactly the runs that were interfered with. The
   ranking uses the minimum. The mean is published beside it, and the gap between them is a
   measurement of how contended the machine was.

2. GROSS OR NET of idle. A GPU sitting at 29 W draws that whether or not it is doing anything, so a
   model that takes twice as long accumulates twice the idle draw even if it computes nothing extra.

     GROSS is what the wall socket paid: the whole integral, idle included. It is the honest answer
     to "what did this cost me".
     NET subtracts the measured idle power over the same duration. It is the honest answer to "what
     did the work cost", and it is the one that compares models rather than schedules.

   Both are computed. The leaderboard ranks on NET and shows GROSS, because the question the task
   asks is about the models.

3. WHAT TO DO WITH ZERO CORRECT. Joules per correct answer is undefined when nothing is correct,
   and it is not infinity, and it is not "worst". A model that answered nothing correctly is
   reported as UNDEFINED and left out of the ranking with a line saying so, because ranking it
   last would imply it was merely inefficient rather than unable.
"""

from __future__ import annotations

import json
import pathlib
import statistics

from . import tasks as tasks_mod

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"

# Last resort only, for a run that recorded no power distribution at all. Measured on this card
# over 40 seconds with three models resident: p0 10.1 W, p5 10.3 W, p10 10.4 W. An earlier value
# of 29.5 came from a handful of readings taken while the card was already busy, which is the same
# mistake in miniature as the one the floor logic above exists to avoid. Any real run supplies its
# own floor and never reaches this line.
FALLBACK_IDLE_WATTS = 10.3


def load_runs(directory=None, regrade=True) -> list:
    """Load the recorded runs, re-deriving every verdict from the stored answer text.

    The runs carry the verdict that was recorded at the time, and trusting it would be easier. It
    would also mean the GRADER is not part of the measurement: a change to how answers are judged
    would leave every published figure untouched, because every figure came from a file rather than
    from the grader. That is not hypothetical here. The grading rule was tightened after the runs
    were taken, when it turned out to be crediting a model for answers it never gave, and the
    published numbers had to move with it.

    So the model's ANSWER TEXT is the data and the verdict is derived. The stored verdict becomes a
    cross-check that a test compares against, and the disagreements are the record of the rule
    changing rather than something hidden.
    """
    directory = RUNS if directory is None else pathlib.Path(directory)
    runs = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    if not regrade:
        return runs
    for run in runs:
        for attempt in run["attempts"]:
            attempt["recorded_correct"] = attempt["correct"]
            attempt["correct"] = tasks_mod.check(attempt.get("answer", ""),
                                                 tasks_mod.BY_ID[attempt["task_id"]])
    return runs


def idle_watts(run: dict) -> float:
    """The idle floor, taken from stretches the card was VERIFIED quiet during this run.

    An earlier version took the quieter of two general observations made before and after the run.
    On a shared machine both of those can catch somebody else's inference: they came back at 77 W
    on a card whose real floor is 29 W, and subtracting 77 W removed almost all the measured
    energy, turning a whole run into 3 joules and 0.1 joules per correct answer. A floor that is
    too high does not add noise, it deletes the signal.

    Two earlier definitions were wrong in opposite directions, and both are worth stating because
    each looked reasonable.

      A "quiet window" median read 59.5 W where the card's real floor was near 10 W, because a
      1.5-second window can sit well above the floor while the card is still spinning down.

      The 5th percentile of EVERY sample in the run read 25.9 W, which is better but is not a floor
      either: during a run most samples are work, so the bottom of that distribution is the bottom
      of the work.

    What is used is the median of the samples that were CLASSIFIED IDLE, which is the population
    the question is actually about.
    """
    # The median power among samples that were classified idle. Stated as the counterfactual it
    # is: what the card would have been drawing had this model not run, on a machine with models
    # resident and other work coming and going.
    floor = run.get("quiet_percentiles", {}).get("p50")
    if isinstance(floor, (int, float)) and floor > 0:
        return float(floor)

    quiet = [a.get("quiet_watts") for a in run.get("attempts", [])]
    quiet = [w for w in quiet if isinstance(w, (int, float)) and w > 0]
    if quiet:
        return min(quiet)

    # Nothing was ever verified quiet. The lowest instantaneous reading seen inside the measured
    # windows is the next best evidence of the floor, because the card idles between tokens.
    minima = [a.get("min_watts") for a in run.get("attempts", [])]
    minima = [w for w in minima if isinstance(w, (int, float)) and w > 0]
    if minima:
        return statistics.median(minima)
    return FALLBACK_IDLE_WATTS


def per_task(run: dict) -> dict:
    """Collapse repeats into one figure per task, keeping the spread."""
    grouped: dict = {}
    for attempt in run["attempts"]:
        grouped.setdefault(attempt["task_id"], []).append(attempt)

    floor = idle_watts(run)
    out = {}
    for task_id, attempts in grouped.items():
        joules = [a["joules"] for a in attempts]
        # Subtracted over the span the JOULES cover, not the span the request took. Those differ
        # by up to a sampling period at each end, and on a sub-second answer that is most of the
        # window. Using the wrong one mixes two clocks and the result matches neither.
        net = [max(0.0, a["joules"] - floor * a.get("window_seconds", a["seconds"]))
               for a in attempts]
        out[task_id] = {
            "attempts": len(attempts),
            # Correct if it was correct at least once? No: if it was correct EVERY time. At
            # temperature 0 a model that flips between right and wrong on the same prompt is not
            # reliably right, and counting its best run would score luck.
            "correct": all(a["correct"] for a in attempts),
            "correct_runs": sum(1 for a in attempts if a["correct"]),
            "joules_min": min(joules),
            "joules_mean": statistics.mean(joules),
            "joules_max": max(joules),
            "net_joules_min": min(net),
            "net_joules_mean": statistics.mean(net),
            "seconds_min": min(a["seconds"] for a in attempts),
            "tokens": statistics.median(a["eval_count"] for a in attempts),
            "thin": any(a.get("thin") for a in attempts),
        }
    return out


def summarise(run: dict) -> dict:
    tasks = per_task(run)
    correct = [t for t in tasks.values() if t["correct"]]
    total_min = sum(t["joules_min"] for t in tasks.values())
    total_mean = sum(t["joules_mean"] for t in tasks.values())
    total_net = sum(t["net_joules_min"] for t in tasks.values())

    n_correct = len(correct)
    return {
        "model": run["model"],
        "tasks": len(tasks),
        "correct": n_correct,
        "accuracy": n_correct / len(tasks) if tasks else 0.0,
        "idle_watts": round(idle_watts(run), 2),
        "gross_joules": round(total_min, 1),
        "gross_joules_mean_estimator": round(total_mean, 1),
        "net_joules": round(total_net, 1),
        # The gap between the two estimators is how much other work landed inside these windows.
        "contention_joules": round(total_mean - total_min, 1),
        "contention_share": round((total_mean - total_min) / total_mean, 4) if total_mean else 0.0,
        "joules_per_correct_gross": round(total_min / n_correct, 1) if n_correct else None,
        "joules_per_correct_net": round(total_net / n_correct, 1) if n_correct else None,
        "seconds": round(sum(t["seconds_min"] for t in tasks.values()), 1),
        "tokens": int(sum(t["tokens"] for t in tasks.values())),
        "thin_tasks": sum(1 for t in tasks.values() if t["thin"]),
        "warmup_joules": run.get("warmup_joules"),
        "undefined": n_correct == 0,
    }


def leaderboard(runs: list, key: str = "joules_per_correct_net") -> dict:
    rows = [summarise(run) for run in runs]
    ranked = sorted((r for r in rows if not r["undefined"]), key=lambda r: r[key])
    return {
        "ranked": ranked,
        "undefined": [r for r in rows if r["undefined"]],
        "key": key,
    }


def biggest_model_question(runs: list, sizes: dict) -> dict:
    """The question the task actually asks: is the biggest ever the most efficient per solved problem?

    Answered by comparing the largest model present against the winner, rather than by asserting a
    direction. If the biggest model does win, that is the finding and it should be reported as
    such; the interesting outcome is not guaranteed to be the tidy one.
    """
    rows = [summarise(run) for run in runs]
    usable = [r for r in rows if not r["undefined"] and r["model"] in sizes]
    if len(usable) < 2:
        return {"answerable": False,
                "why": f"only {len(usable)} model(s) produced a defined figure, so nothing can be "
                       f"compared"}
    biggest = max(usable, key=lambda r: sizes[r["model"]])
    best = min(usable, key=lambda r: r["joules_per_correct_net"])
    most_accurate = max(usable, key=lambda r: r["accuracy"])
    return {
        "answerable": True,
        "biggest": biggest["model"],
        "biggest_bytes": sizes[biggest["model"]],
        "most_efficient": best["model"],
        "most_accurate": most_accurate["model"],
        "biggest_is_most_efficient": biggest["model"] == best["model"],
        "biggest_is_most_accurate": biggest["model"] == most_accurate["model"],
        "ratio_biggest_to_best": round(
            biggest["joules_per_correct_net"] / best["joules_per_correct_net"], 2)
        if best["joules_per_correct_net"] else None,
        "models": {r["model"]: {"bytes": sizes[r["model"]],
                                "accuracy": r["accuracy"],
                                "joules_per_correct_net": r["joules_per_correct_net"]}
                   for r in usable},
    }
