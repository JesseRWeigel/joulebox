"""Break the measurement on purpose and check something notices.

THREE GATES: a sabotage counts only if it APPLIES, MOVES the fingerprint, and IS CAUGHT.

WHAT IS DORMANT HERE, and it is more than usual. The fingerprint is taken over RECORDED runs, so
any sabotage that only changes how future data would be COLLECTED cannot move it: the thin-window
flag, the contended-start record, storing the whole answer, keeping a window's endpoints, refusing
to evict somebody else's model. Those are dormant by construction and the tests are what must catch
them. Several others are dormant because the recorded data happens not to exercise them: no model
answered nothing, and no task came out correct on some repeats and wrong on others, so the rules
covering those cases are real and unexercised.

DORMANT GUARDS invert gate 2. Several attacks here disable a refusal that never fires on clean
recorded data: the integrator declining a single sample, the runner refusing to evict a model it
did not load, the grader's self-check. Removing those changes no published number, so the
requirement becomes that the output does NOT move and the suite fails anyway.

The dormant ones matter more than usual in this project. Most of what makes an energy figure
trustworthy is code that runs when something has gone wrong: a stalled sampler, a contended card,
a model that answered nothing. None of it is exercised by a clean run, and all of it is what
stands between a plausible number and a true one.
"""
from __future__ import annotations

import pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def fingerprint(tree):
    done = subprocess.run([sys.executable, "scripts/measure.py"], cwd=tree,
                          capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        return None
    for line in done.stderr.splitlines():
        if line.startswith("FINGERPRINT "):
            return line.split()[1]
    return None


def tests_pass(tree):
    done = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                          cwd=tree, capture_output=True, text=True, timeout=900)
    return done.returncode == 0


SABOTAGES = [
    # ---- the integral, which is where the joules come from -------------------------------------
    ("the trapezoid becomes a left-edge rectangle", "joulebox/power.py",
     "        joules += (before.watts + after.watts) / 2.0 * gap",
     "        joules += before.watts * gap", False),
    ("intervals are assumed rather than measured", "joulebox/power.py",
     "        gap = after.seconds - before.seconds",
     "        gap = 0.1", False),
    ("a stalled sampler stops being visible", "joulebox/power.py",
     "        return self.worst_gap_seconds > 5 * self.median_gap_seconds",
     "        return False", True),
    ("one sample is enough to claim an energy", "joulebox/power.py",
     '''    if len(samples) < 2:
        raise Stalled''', '''    if False:
        raise Stalled''', True),
    ("timestamps going backwards are accepted", "joulebox/power.py",
     "        if gap < 0:\n            raise Stalled",
     "        if False:\n            raise Stalled", True),

    # ---- what counts as somebody else on the card ------------------------------------------------
    ("the quiet threshold is loosened until a busy card looks idle", "joulebox/power.py",
     "QUIET_WATTS = 30.0", "QUIET_WATTS = 600.0", False),
    ("utilisation stops disqualifying a window", "joulebox/power.py",
     "QUIET_UTILISATION = 5.0", "QUIET_UTILISATION = 100.0", False),
    ("quiet is decided on power alone", "joulebox/power.py",
     "    return sample.watts < QUIET_WATTS and sample.utilisation <= QUIET_UTILISATION",
     "    return sample.watts < QUIET_WATTS", True),

    # ---- the estimator, which is the whole method on a shared card -------------------------------
    ("the mean replaces the minimum, so interference sets the figure", "joulebox/analyse.py",
     '''            "joules_min": min(joules),''', '''            "joules_min": statistics.mean(joules),''',
     False),
    ("the net figure stops subtracting idle", "joulebox/analyse.py",
     '''        net = [max(0.0, a["joules"] - floor * a.get("window_seconds", a["seconds"]))
               for a in attempts]''',
     '''        net = [a["joules"] for a in attempts]''', False),
    ("the idle floor is read from every sample instead of the idle ones", "joulebox/analyse.py",
     '''    floor = run.get("quiet_percentiles", {}).get("p50")''',
     '''    floor = run.get("power_percentiles", {}).get("p50")''', False),
    ("net energy is allowed to go negative", "joulebox/analyse.py",
     '''        net = [max(0.0, a["joules"] - floor * a.get("window_seconds", a["seconds"]))''',
     '''        net = [(a["joules"] - floor * a.get("window_seconds", a["seconds"]))''', False),
    ("correct once counts as correct", "joulebox/analyse.py",
     '''            "correct": all(a["correct"] for a in attempts),''',
     '''            "correct": any(a["correct"] for a in attempts),''', True),
    ("the contention gap stops being reported", "joulebox/analyse.py",
     '''        "contention_joules": round(total_mean - total_min, 1),''',
     '''        "contention_joules": 0.0,''', False),
    ("a model that answered nothing is ranked last instead of undefined", "joulebox/analyse.py",
     '''        "undefined": n_correct == 0,''', '''        "undefined": False,''', True),
    ("undefined models are dropped from the report entirely", "joulebox/analyse.py",
     '''        "undefined": [r for r in rows if r["undefined"]],''',
     '''        "undefined": [],''', True),

    # ---- the grader ------------------------------------------------------------------------------
    ("the conclusion stops being the end of the reply", "joulebox/tasks.py",
     "        if re.search(pattern, body[-TAIL:]):",
     "        if re.search(pattern, body):", False),
    ("an answer matches inside a longer number", "joulebox/tasks.py",
     '''        pattern = r"(?<![\\w.])" + re.escape(target) + r"(?![\\w])"''',
     '''        pattern = re.escape(target)''', True),
    ("thousands separators stop being folded", "joulebox/tasks.py",
     '''    text = text.replace(",", "")''', "", False),
    ("an empty answer becomes correct", "joulebox/tasks.py",
     '''    body = normalise(text)
    if not body:
        return False''',
     '''    body = normalise(text)
    if not body:
        return True''', False),
    ("the grader's self-check stops refusing", "joulebox/tasks.py",
     '''    if missed:
        raise GraderBroken''', '''    if False:
        raise GraderBroken''', True),
    ("the self-check stops testing that wrong answers are rejected", "joulebox/tasks.py",
     '''    if accepted_wrong:
        raise GraderBroken''', '''    if False:
        raise GraderBroken''', True),
    ("a reference answer is quietly changed", "joulebox/tasks.py",
     '''    Task("a1", ARITHMETIC, "What is 4817 plus 2695? Give the number.", "7512"),''',
     '''    Task("a1", ARITHMETIC, "What is 4817 plus 2695? Give the number.", "7513"),''', False),

    # ---- the runner's refusals, dormant on recorded data -------------------------------------------
    ("the runner will evict a model it did not load", "joulebox/runner.py",
     '''    if not fit["fits"]:
        raise Blocked''', '''    if False:
        raise Blocked''', True),
    # REMOVED, with the reason: renumbering the warm-up attempt changes nothing. Its result is
    # bound to a local and never appended to the attempt list, so the repeat number it carries is
    # never read by anything. A sabotage that cannot make the system wrong is not a sabotage, and
    # a test asserting the number would be testing a label. The property that matters, that the
    # warm-up is excluded from the recorded attempts, is tested in tests/test_runner.py.
    ("a thin window stops being flagged", "joulebox/runner.py",
     "        thin=energy.samples < 6,", "        thin=False,", True),
    ("a contended start stops being recorded", "joulebox/runner.py",
     "        quiet_start=quiet_start,", "        quiet_start=True,", True),
    ("the whole answer stops being stored", "joulebox/runner.py",
     "        answer=answer, prompt_eval_count=", "        answer=answer[:20], prompt_eval_count=",
     True),
    ("the window loses its endpoints", "joulebox/power.py",
     '''        if before:
            inside.insert(0, before[-1])''', '''        if False:
            inside.insert(0, before[-1])''', True),
]


def main() -> int:
    baseline = fingerprint(ROOT)
    if baseline is None:
        print("the clean tree does not fingerprint")
        return 1
    print(f"clean fingerprint {baseline}")

    with tempfile.TemporaryDirectory() as area:
        null = pathlib.Path(area) / "a-different-name-entirely"
        shutil.copytree(ROOT, null, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        if fingerprint(null) != baseline:
            print("NULL CONTROL FAILED: an untouched copy fingerprints differently")
            return 1
    print("null control: an untouched copy under a different name fingerprints identically")

    if not tests_pass(ROOT):
        print("the clean tree does not pass its own tests")
        return 1

    caught = dormant = 0
    failures = []
    for name, relative, find, replace, is_dormant in SABOTAGES:
        with tempfile.TemporaryDirectory() as area:
            tree = pathlib.Path(area) / "work"
            shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            target = tree / relative
            text = target.read_text()
            if find not in text:
                print(f"  GATE 1 FAIL  {name}: the text it edits is not there")
                failures.append(name); continue
            target.write_text(text.replace(find, replace, 1))

            after = fingerprint(tree)
            if after is None:
                caught += 1
                print(f"  caught       {name} (the measurement stopped running at all)")
                continue
            if is_dormant:
                if after != baseline:
                    print(f"  GATE 2 FAIL  {name}: marked dormant but it moved the output")
                    failures.append(name); continue
            elif after == baseline:
                print(f"  GATE 2 FAIL  {name}: the output did not move, so it reached nothing")
                failures.append(name); continue

            if tests_pass(tree):
                print(f"  GATE 3 FAIL  {name}: NOT CAUGHT, the suite passed on a broken tree")
                failures.append(name); continue

            caught += 1
            dormant += is_dormant
            print(f"  caught       {name} ({'dormant' if is_dormant else 'output moved'})")

    print(f"\n{caught} of {len(SABOTAGES)} sabotages caught ({dormant} under the dormant rule)")
    for name in failures:
        print(f"  FAIL {name}")
    if failures:
        print("SABOTAGE SUITE FAILED"); return 1
    print("SABOTAGE SUITE PASSED"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
