"""Run a model over the task set and attribute energy to it, on a machine that is not yours alone.

THE PROBLEM THIS FILE EXISTS TO SOLVE. The card this was built on runs somebody else's work: a
Minecraft agent swarm driving a 20B model through the same Ollama. Measured over 45 seconds the GPU
was idle 61% of the time, with bursts to 371 W and 96% utilisation, and the longest continuous
quiet stretch was 18 seconds. Waiting for the machine to be free was not an option, and neither was
stopping somebody else's system to take a benchmark.

TWO IDEAS MAKE IT MEASURABLE ANYWAY.

  CONTAMINATION IS ONE-SIDED. Another process using the GPU during a window can only ADD power to
  the trace. It cannot subtract. So over repeated runs of the same task the MINIMUM energy is the
  least contaminated estimate, and the mean is not: the mean is dragged upward by exactly the runs
  that were interfered with. Every task is therefore run several times and ranked on its minimum,
  with the mean and the spread published beside it so the reader can see how much interference
  there was.

  A WINDOW STARTS ONLY FROM VERIFIED QUIET. Each measurement waits for the card to be continuously
  quiet before it begins. That does not guarantee quiet throughout, which is what the minimum is
  for, but it removes the runs that were contended before they even started.

WHAT IS NOT DONE, and would be wrong: subtracting an estimate of the other process's draw. That
number is not knowable from outside, and a leaderboard resting on it would be a leaderboard of
guesses. Contaminated runs are discarded or out-voted, never corrected.

IT WILL NOT EVICT A MODEL IT DID NOT LOAD. Ollama unloads a resident model to make room for a new
one. Doing that here would break the system that was already running, so `fits_alongside` refuses
any model that does not fit in free VRAM.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import time

from . import power as power_mod
from . import tasks as tasks_mod

OLLAMA = "http://localhost:11434"
DEFAULT_OPTIONS = {"temperature": 0, "seed": 11, "top_p": 1.0, "num_predict": 512}
DEFAULT_REPEATS = 3


@dataclasses.dataclass(frozen=True)
class Attempt:
    task_id: str
    repeat: int
    correct: bool
    joules: float
    # Wall time the request took.
    seconds: float
    # The span the ENERGY was integrated over, which is not the same number. The window keeps the
    # samples just outside it, so the integral covers slightly more time than the request did.
    # Recording only one of these and dividing by the other produces a power that matches neither,
    # which is what an independent recomputation first flagged.
    window_seconds: float
    mean_watts: float
    peak_watts: float
    min_watts: float
    samples: int
    stalled: bool
    # A window shorter than a few sampling periods is integrated over two or three gaps, and the
    # result is coarse. Flagged rather than dropped: short answers are cheap answers, and dropping
    # them would delete the very cases that make a model efficient.
    thin: bool
    # Whether the card was verifiably quiet just before this attempt began. False does not
    # invalidate the number, it explains why it may be high.
    quiet_start: bool
    # Power during the verified-quiet stretch immediately before this attempt, or None if the
    # card never went quiet. The idle floor is built from these.
    quiet_watts: float | None
    answer: str
    prompt_eval_count: int
    eval_count: int


class Blocked(RuntimeError):
    pass


def _post(path: str, body: dict, timeout: int = 600) -> dict:
    done = subprocess.run(
        ["curl", "-sS", "--max-time", str(timeout), f"{OLLAMA}{path}",
         "-H", "Content-Type: application/json", "-d", json.dumps(body)],
        capture_output=True, text=True)
    if done.returncode != 0:
        raise Blocked(f"ollama could not be reached: {done.stderr.strip()[:300]}")
    try:
        return json.loads(done.stdout)
    except ValueError:
        raise Blocked(f"ollama returned unreadable JSON: {done.stdout[:300]}") from None


def _get(path: str, timeout: int = 30) -> dict:
    done = subprocess.run(["curl", "-sS", "--max-time", str(timeout), f"{OLLAMA}{path}"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise Blocked(f"ollama could not be reached: {done.stderr.strip()[:300]}")
    try:
        return json.loads(done.stdout)
    except ValueError:
        raise Blocked(f"ollama returned unreadable JSON: {done.stdout[:300]}") from None


def resident() -> list:
    """Models Ollama currently holds in memory, and how big they are."""
    return [{"name": m["name"], "bytes": m.get("size", 0), "vram_bytes": m.get("size_vram", 0)}
            for m in _get("/api/ps").get("models", [])]


def catalogue() -> list:
    return [{"name": m["name"], "bytes": m.get("size", 0)}
            for m in _get("/api/tags").get("models", [])]


def free_vram_mib() -> float:
    done = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30)
    total, used = (float(x.strip()) for x in done.stdout.strip().splitlines()[0].split(","))
    return total - used


def fits_alongside(model: str, headroom_mib: float = 1500.0) -> dict:
    """Whether loading `model` would evict something already resident.

    Ollama makes room by unloading, silently and without asking. On a shared machine that breaks
    whatever was using the evicted model, so a model that does not fit is skipped and said so,
    rather than measured at somebody else's expense.
    """
    already = {m["name"] for m in resident()}
    if model in already:
        return {"fits": True, "reason": "already resident", "needed_mib": 0.0,
                "free_mib": free_vram_mib()}
    size = next((m["bytes"] for m in catalogue() if m["name"] == model), None)
    if size is None:
        return {"fits": False, "reason": f"{model} is not installed", "needed_mib": 0.0,
                "free_mib": free_vram_mib()}
    needed = size / (1024 * 1024) + headroom_mib
    free = free_vram_mib()
    return {"fits": free >= needed, "needed_mib": round(needed, 1), "free_mib": round(free, 1),
            "reason": "" if free >= needed else
                      f"needs about {needed:.0f} MiB and {free:.0f} MiB is free, so loading it "
                      f"would evict a model this project did not load"}


def run_task(task, model: str, sampler, options: dict, repeat: int,
             quiet_seconds: float = 1.5, quiet_timeout: float = 20.0) -> Attempt:
    """One task, one attempt, recording whether it began from verified quiet.

    Waiting for quiet was originally a precondition that raised when it could not be met. On a
    genuinely busy machine that aborts the whole run: measured here, the card went from 61% idle to
    0% idle and 357 W sustained, and every task would have burnt its timeout and then given up. An
    aborted run measures nothing, which is worse than a contended run measured and labelled.

    So a contended start is now a FACT ABOUT THE ATTEMPT rather than a reason to stop. The attempt
    carries `quiet_start`, the minimum-across-repeats estimator out-votes the contaminated ones,
    and the analysis reports how many attempts began contended so a reader can see how much of the
    run happened on a busy card.
    """
    quiet_start = True
    quiet_watts = None
    try:
        window = power_mod.wait_for_quiet(seconds=quiet_seconds, timeout=quiet_timeout)
        # The power drawn during a stretch the card was VERIFIED quiet. This is the idle floor,
        # and it is the only trustworthy one here. Taking the floor from a general observation
        # instead gave 77 W on a machine whose real floor is 29 W, because the observation caught
        # somebody else's inference; subtracting 77 W then erased the entire signal and produced
        # 0.1 joules per correct answer, which is the sort of number that gets published.
        quiet_watts = window["median_watts"]
    except power_mod.Stalled:
        quiet_start = False

    started = time.time()
    payload = _post("/api/generate", {
        "model": model, "prompt": task.prompt, "stream": False, "think": False,
        "keep_alive": "5m", "options": options,
    })
    ended = time.time()

    # Wait for the sample that closes the window to actually arrive. The sampler appends on a
    # separate thread, so slicing the instant the request returns can find no sample after `ended`
    # and silently integrate over a shorter span than the work took. On sub-second answers that is
    # most of the window: the independent checker found three attempts whose joules implied 16 W
    # across a window whose own samples averaged 27 W, which is the shape of a truncated integral.
    time.sleep(2.5 * sampler.interval_ms / 1000.0)

    window = sampler.slice(started, ended)
    try:
        energy = power_mod.integrate(window)
    except power_mod.Stalled as error:
        raise Blocked(f"{task.id} repeat {repeat}: {error}") from None

    answer = payload.get("response", "")
    return Attempt(
        task_id=task.id, repeat=repeat, correct=tasks_mod.check(answer, task),
        joules=energy.joules, seconds=ended - started, window_seconds=energy.seconds,
        mean_watts=energy.mean_watts,
        peak_watts=energy.peak_watts, min_watts=energy.min_watts,
        samples=energy.samples, stalled=energy.stalled,
        thin=energy.samples < 6,
        quiet_start=quiet_start,
        quiet_watts=quiet_watts,
        # The WHOLE answer, not a tail. The stored answer is the evidence for the verdict
        # beside it, and a truncated one cannot be re-graded or disputed later. They are a few
        # hundred bytes each.
        answer=answer, prompt_eval_count=payload.get("prompt_eval_count", 0),
        eval_count=payload.get("eval_count", 0),
    )


def run_model(model: str, repeats: int = DEFAULT_REPEATS, options: dict | None = None,
              task_list=None, on_progress=None) -> dict:
    """Every task, `repeats` times, with the card watched throughout."""
    tasks_mod.self_check()

    fit = fits_alongside(model)
    if not fit["fits"]:
        raise Blocked(f"refusing to measure {model}: {fit['reason']}")

    options = dict(DEFAULT_OPTIONS if options is None else options)
    task_list = tasks_mod.TASKS if task_list is None else task_list
    before = power_mod.observe(seconds=3.0)

    attempts = []
    with power_mod.Sampler() as sampler:
        # One warm attempt that is thrown away. The first call loads the model, and load energy is
        # a real cost that belongs to a different question than "what does an answer cost".
        warm = run_task(task_list[0], model, sampler, options, repeat=-1)
        for repeat in range(repeats):
            for task in task_list:
                attempt = run_task(task, model, sampler, options, repeat)
                attempts.append(attempt)
                if on_progress:
                    on_progress(attempt)

    after = power_mod.observe(seconds=3.0)
    # The whole run's power distribution. The idle floor is read from its bottom, which is the
    # only estimate that survives a card somebody else is also using.
    distribution = power_mod.percentiles(sampler.samples)
    return {
        "power_percentiles": distribution,
        "quiet_percentiles": power_mod.quiet_percentiles(sampler.samples),
        "quiet_sample_count": sum(1 for s in sampler.samples if power_mod.looks_quiet(s)),
        # The whole trace, published. A measurement project that keeps its raw data to itself is
        # asking to be believed rather than checked, and every figure here is derived from these
        # rows. Rounded to keep the file readable; the integral is insensitive to the last digit.
        "trace": [[round(s.seconds, 3), round(s.watts, 2), round(s.utilisation)]
                  for s in sampler.samples],
        "model": model,
        "repeats": repeats,
        "options": options,
        "attempts": [dataclasses.asdict(a) for a in attempts],
        "warmup_joules": round(warm.joules, 2),
        "gpu_before": before,
        "gpu_after": after,
        "resident_at_end": resident(),
        "sampler_dropped_lines": sampler.dropped,
        "sensor": power_mod.measure_sensor_period(seconds=4.0),
    }
