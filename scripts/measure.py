"""The fingerprint: every published number, computed from the recorded runs.

Model calls and power draw are not reproducible, so the fingerprint is NOT taken over fresh
measurement. It is taken over the ANALYSIS applied to the runs committed in data/runs/, plus the
task set and the grader that produced them. An edit to any of those moves this hash; an edit that
moves nothing reached nothing the results depend on.

The grader and the integrator are both included deliberately. Both are instruments, and an
instrument that no measurement exercises is an instrument no sabotage can be caught breaking.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import analyse, power, tasks

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Synthetic traces with values known in advance, so the integrator is measured rather than merely
# executed. Real power data cannot do this: there is nothing to compare its answer against.
TRACES = {
    "constant-100W-10s": [(i * 0.1, 100.0) for i in range(101)],
    "ramp-0-to-100W-10s": [(i * 0.1, float(i)) for i in range(101)],
    "step": [(0.0, 0.0), (1.0, 100.0), (2.0, 100.0)],
    "uneven-gap": [(0.0, 100.0), (0.1, 100.0), (5.1, 100.0)],
}


def sizes() -> dict:
    """Model sizes, read from the runs themselves so this needs no live Ollama."""
    out = {}
    for run in analyse.load_runs():
        for entry in run.get("resident_at_end", []):
            if entry.get("bytes"):
                out[entry["name"]] = entry["bytes"]
    return out


def measurements() -> dict:
    runs = analyse.load_runs()
    out: dict = {"runs": len(runs), "models": sorted(r["model"] for r in runs)}

    out["summaries"] = {}
    for run in runs:
        summary = analyse.summarise(run)
        out["summaries"][run["model"]] = summary
        out.setdefault("per_task", {})[run["model"]] = {
            task_id: {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in stats.items()}
            for task_id, stats in sorted(analyse.per_task(run).items())
        }

    board = analyse.leaderboard(runs)
    out["leaderboard"] = {
        "key": board["key"],
        "ranked": [r["model"] for r in board["ranked"]],
        "undefined": [r["model"] for r in board["undefined"]],
    }
    out["biggest_model_question"] = analyse.biggest_model_question(runs, sizes())

    # How contended the machine was while these were taken, which bounds what the numbers mean.
    out["conditions"] = {}
    for run in runs:
        attempts = run["attempts"]
        out["conditions"][run["model"]] = {
            "attempts": len(attempts),
            "contended_starts": sum(1 for a in attempts if not a.get("quiet_start", True)),
            "thin_windows": sum(1 for a in attempts if a.get("thin")),
            "stalled_windows": sum(1 for a in attempts if a.get("stalled")),
            "dropped_lines": run.get("sampler_dropped_lines", 0),
            "sensor_period_ms": run.get("sensor", {}).get("period_ms"),
        }

    # The integrator, measured against traces whose answers are known.
    out["integrator"] = {}
    for name, pairs in TRACES.items():
        samples = [power.Sample(t, w, 0.0, 0.0, 0.0) for t, w in pairs]
        energy = power.integrate(samples)
        out["integrator"][name] = {"joules": round(energy.joules, 6),
                                   "seconds": round(energy.seconds, 6),
                                   "stalled": energy.stalled}

    # The grader, on its own answers and on wrong ones.
    out["grader"] = {
        "tasks": len(tasks.TASKS),
        "categories": {name: len(group) for name, group in tasks.by_category().items()},
        "answers_digest": hashlib.sha256(
            "\n".join(f"{t.id}={t.answer}" for t in tasks.TASKS).encode()).hexdigest()[:16],
        "prompts_digest": hashlib.sha256(
            "\n".join(t.prompt for t in tasks.TASKS).encode()).hexdigest()[:16],
        "accepts_own_answers": all(tasks.check(t.answer, t) for t in tasks.TASKS),
        "rejects_empty": not any(tasks.check("", t) for t in tasks.TASKS),
        "normalise_probe": tasks.normalise("The answer is **42,441**."),
        "extract_probes": {
            "trailing": tasks.extract("so the answer is 7512.", "7512"),
            "with_working": tasks.extract("4817+2000=6817, then 7512", "7512"),
            "word": tasks.extract("the longest word is corridor", "corridor"),
        },
    }
    out["quiet_thresholds"] = {"watts": power.QUIET_WATTS,
                               "utilisation": power.QUIET_UTILISATION}
    out["idle_fallback_watts"] = analyse.FALLBACK_IDLE_WATTS
    return out


def fingerprint(data=None) -> str:
    data = measurements() if data is None else data
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


if __name__ == "__main__":
    data = measurements()
    if "--json" in sys.argv:
        print(json.dumps(data, indent=1, sort_keys=True, default=str))
    else:
        print(json.dumps(data, sort_keys=True, default=str))
        print(f"FINGERPRINT {fingerprint(data)}", file=sys.stderr)
