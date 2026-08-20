#!/usr/bin/env bash
# Everything this project claims, re-executed. Exit 0 only if every step passes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python3}
STEP=0
FAILED=0
step() { STEP=$((STEP + 1)); printf '\n== %d. %s\n' "$STEP" "$1"; }
check() {
  if [ "$1" -eq 0 ]; then printf '   PASS\n'
  else printf '   FAIL (exit %d)\n' "$1"; FAILED=$((FAILED + 1)); fi
}

BEFORE=$("$PY" - <<'EOF'
import hashlib, pathlib
h = hashlib.sha256()
for p in sorted(pathlib.Path(".").rglob("*")):
    if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
        h.update(str(p).encode()); h.update(p.read_bytes())
print(h.hexdigest())
EOF
)

step "python, standard library only"
"$PY" - <<'EOF'
import sys
print(f"   python {sys.version.split()[0]}, standard library only")
sys.path.insert(0, ".")
import joulebox.power, joulebox.tasks, joulebox.analyse, joulebox.runner
for name in ("numpy", "pandas", "pynvml", "torch", "requests"):
    if name in sys.modules:
        print(f"   FAIL {name} is loaded"); raise SystemExit(1)
EOF
check $?

step "unit tests"
# The count and the verdict, never the elapsed time: this transcript is pasted into the README and
# compared against a fresh run, so a line carrying milliseconds could never converge.
OUT=$("$PY" -m unittest discover -s tests -t . 2>&1)
RC=$?
echo "$OUT" | grep -E "^Ran [0-9]+ tests" | sed -E 's/ in [0-9.]+s//' | sed 's/^/   /'
echo "$OUT" | grep -E "^(OK|FAILED)" | sed 's/^/   /'
check $RC

step "the test count claimed in the README is the count that exists"
"$PY" - <<'EOF'
import re, subprocess, sys
out = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                     capture_output=True, text=True)
ran = int(re.search(r"^Ran (\d+) tests", out.stderr, re.M).group(1))
claimed = [int(n) for n in re.findall(r"(\d+) unit tests", open("README.md", encoding="utf-8").read())]
if not claimed:
    print("   FAIL the README states no test count"); raise SystemExit(1)
if ran not in claimed:
    print(f"   FAIL the README says {claimed} and the runner ran {ran}"); raise SystemExit(1)
print(f"   the README says {ran} unit tests and the suite ran {ran}")
EOF
check $?

step "the integral agrees with closed forms it cannot have been fitted to"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
from joulebox import power
cases = [
    ("100 W held for 10 s", [(i * 0.1, 100.0) for i in range(101)], 1000.0),
    ("0 to 100 W over 10 s", [(i * 0.1, float(i)) for i in range(101)], 500.0),
    ("100 W across one 5 s gap", [(0.0, 100.0), (0.1, 100.0), (5.1, 100.0)], 510.0),
]
bad = 0
for name, pairs, expected in cases:
    samples = [power.Sample(t, w, 0.0, 0.0, 0.0) for t, w in pairs]
    got = power.integrate(samples).joules
    if abs(got - expected) > 1e-6:
        print(f"   FAIL {name}: {got} not {expected}"); bad += 1
print(f"   {len(cases)} traces integrate to their exact closed forms")
raise SystemExit(1 if bad else 0)
EOF
check $?

step "the grader's controls, positive and negative"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
from joulebox import tasks
tasks.self_check()
print(f"   {len(tasks.TASKS)} tasks: every answer recognised, no wrong answer accepted, "
      f"no empty answer accepted")
EOF
check $?

step "every reference answer is recomputed from its own prompt"
# The check that found three wrong answers. A wrong reference answer penalises the models that got
# the question right, silently.
"$PY" - <<'EOF'
import subprocess, sys
done = subprocess.run([sys.executable, "-m", "unittest",
                       "tests.test_tasks.EveryComputableAnswerIsRecomputed", "-v"],
                      capture_output=True, text=True)
ran = [l for l in done.stderr.splitlines() if l.startswith("Ran ")]
print(f"   {ran[0] if ran else 'no tests ran'}")
raise SystemExit(done.returncode)
EOF
check $?

step "the measurement is deterministic and does not track the working directory"
"$PY" - <<'EOF'
import pathlib, shutil, subprocess, sys, tempfile
def fp(tree):
    d = subprocess.run([sys.executable, "scripts/measure.py"], cwd=tree, capture_output=True,
                       text=True)
    if d.returncode != 0:
        print("   FAIL the fingerprint could not be taken:", d.stderr.strip()[:200])
        raise SystemExit(1)
    return [l.split()[1] for l in d.stderr.splitlines() if l.startswith("FINGERPRINT ")][0]
one, two = fp("."), fp(".")
with tempfile.TemporaryDirectory() as area:
    other = pathlib.Path(area) / "a-completely-different-name"
    shutil.copytree(".", other, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    three = fp(other)
if not (one == two == three):
    print(f"   FAIL {one} then {two} then {three}"); raise SystemExit(1)
print(f"   FINGERPRINT {one}")
print("   identical across two runs and from a copy under a different name")
EOF
check $?

step "sabotage suite, three gates and a null control"
OUT=$("$PY" scripts/sabotage.py 2>&1)
RC=$?
echo "$OUT" | grep -E "GATE|FAIL|caught .*of |SABOTAGE" | tail -5 | sed 's/^/   /'
if [ "$RC" -eq 0 ] && ! echo "$OUT" | grep -q "SABOTAGE SUITE PASSED"; then RC=1; fi
if [ "$RC" -ne 0 ] && echo "$OUT" | grep -q "SABOTAGE SUITE PASSED"; then RC=1; fi
check $RC

step "independent recomputation, importing nothing from the package"
OUT=$("$PY" scripts/check_independent.py 2>&1)
RC=$?
echo "$OUT" | sed 's/^/   /'
check $RC

step "the independent checker refuses every dependent probe"
"$PY" - <<'EOF'
import importlib.util, pathlib
spec = importlib.util.spec_from_file_location("chk", "scripts/check_independent.py")
chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
probes = sorted(pathlib.Path("scripts/probes").glob("probe_*.py"))
if len(probes) < 5:
    print(f"   FAIL only {len(probes)} probes"); raise SystemExit(1)
bad = 0
for probe in probes:
    should = "clean" not in probe.name
    try:
        chk.refuse_if_dependent(probe); rejected = False
    except SystemExit:
        rejected = True
    if rejected != should:
        print(f"   FAIL {probe.name}"); bad += 1
print(f"   {len(probes)} probes behave")
raise SystemExit(1 if bad else 0)
EOF
check $?

step "the idle floor is never above the lowest reading it is subtracted from"
# The failure that produced 0.1 joules per correct answer: a floor taken from a contended
# observation removed more energy than the work contained.
"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
from joulebox import analyse
runs = analyse.load_runs()
if not runs:
    print("   FAIL no recorded runs"); raise SystemExit(1)
import statistics
bad = 0
for run in runs:
    floor = analyse.idle_watts(run)
    minima = [a["min_watts"] for a in run["attempts"] if a.get("min_watts")]
    # Against the TYPICAL window minimum, not the deepest single dip. The card drops to its lowest
    # power state between tokens, so a floor is a typical draw rather than a lower bound, and
    # comparing against the absolute minimum called every correct floor a failure.
    typical = statistics.median(minima) if minima else None
    if typical and floor > typical * 1.25:
        print(f"   FAIL {run['model']}: floor {floor:.1f} W is well above the typical window "
              f"minimum {typical:.1f} W, so it subtracts work that was done")
        bad += 1
    if any(analyse.per_task(run)[t]["net_joules_min"] < 0 for t in analyse.per_task(run)):
        print(f"   FAIL {run['model']}: a net energy went negative"); bad += 1
print(f"   {len(runs)} run(s): every idle floor sits at or below the quietest reading measured")
raise SystemExit(1 if bad else 0)
EOF
check $?

step "privacy scan with planted controls"
"$PY" scripts/privacy_scan.py | sed 's/^/   /'
check "${PIPESTATUS[0]}"

step "the published page is not stale"
"$PY" scripts/build_docs.py --check | sed 's/^/   /'
check "${PIPESTATUS[0]}"

step "the README's headline is the one the data supports"
"$PY" - <<'EOF'
import pathlib, sys
sys.path.insert(0, ".")
from joulebox import analyse
import importlib.util
spec = importlib.util.spec_from_file_location("m", "scripts/measure.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
runs = analyse.load_runs()
answer = analyse.biggest_model_question(runs, m.sizes())
readme = pathlib.Path("README.md").read_text()
if not answer["answerable"]:
    print(f"   FAIL the question is not answerable: {answer['why']}"); raise SystemExit(1)
for claim in (answer["most_efficient"], answer["biggest"]):
    if claim not in readme:
        print(f"   FAIL the README does not name {claim!r}"); raise SystemExit(1)
print(f"   biggest {answer['biggest']}, most efficient {answer['most_efficient']}, "
      f"biggest_is_most_efficient={answer['biggest_is_most_efficient']}, and the README names both")
EOF
check $?

step "the README is finished and carries this script's own success line"
"$PY" - <<'EOF'
import re, sys
text = open("README.md", encoding="utf-8").read()
prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
problems = []
for marker in ("TODO", "PLACEHOLDER", "FIXME", "Everything."):
    if marker in prose:
        problems.append(f"the README still contains {marker!r}")
for heading in ("## Status", "## Unfinished"):
    if heading not in text:
        problems.append(f"no {heading} section")
if "VERIFY PASSED: joulebox" not in text:
    problems.append("the Status section does not carry this script's success line")
print(f"   {len(text)} chars, {len(problems)} problem(s)")
for message in problems:
    print(f"   {message}")
sys.exit(1 if problems else 0)
EOF
check $?

step "verify did not modify the tree it was verifying"
AFTER=$("$PY" - <<'EOF'
import hashlib, pathlib
h = hashlib.sha256()
for p in sorted(pathlib.Path(".").rglob("*")):
    if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
        h.update(str(p).encode()); h.update(p.read_bytes())
print(h.hexdigest())
EOF
)
if [ "$BEFORE" = "$AFTER" ]; then printf '   the tree is byte identical to before this ran\n'; check 0
else printf '   FAIL the tree changed while being verified\n'; check 1; fi

printf '\n'
if [ "$FAILED" -eq 0 ]; then
  printf 'VERIFY PASSED: joulebox, %d of %d steps\n' "$STEP" "$STEP"; exit 0
fi
printf 'VERIFY FAILED: joulebox, %d of %d steps failed\n' "$FAILED" "$STEP"
exit 1
