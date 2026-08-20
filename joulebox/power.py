"""Turn a stream of power readings into an amount of energy, and be honest about what that is.

Energy is the integral of power over time. Everything hard about this file is in the difference
between that sentence and the number a leaderboard prints.

WHAT WAS MEASURED BEFORE ANY OF THIS WAS WRITTEN, because the answers set the design:

  There is no hardware energy counter on this driver. `total_energy_consumption` is not a field
  nvidia-smi will answer, so the energy here is INTEGRATED FROM SAMPLES and is an estimate. A
  project that had the counter would not need most of this file, and would be more accurate.

  The power sensor updates about every 91 ms. Sampled at 50 ms the readings arrive in pairs of
  identical values: 60 samples contained 33 distinct plateaus. So sampling faster than about
  100 ms adds no information, and the catalog's 100 ms is roughly the fastest rate that is not
  fooling itself. `measure_sensor_period` reproduces that number rather than trusting this
  paragraph.

  One nvidia-smi call costs about 32 ms to spawn. Sampling by repeated invocation therefore
  spends a third of every interval on process startup and cannot reach 100 ms honestly, so the
  sampler runs ONE long-lived process with `-lms` and reads its lines.

TIMESTAMPS COME FROM THE DEVICE, not from when this process got round to reading a line. Python
reading a pipe is subject to scheduling and buffering, and an interval that is wrong by 20 ms is
an energy figure that is wrong by 20 ms of power. nvidia-smi stamps each sample itself.

TRAPEZOIDAL, NOT RECTANGULAR. Summing `power * interval` assumes power was constant across each
gap and biases the total toward whichever end of the gap the sample came from. The trapezoid rule
averages the two endpoints. Over a run with sharp load transitions the difference is small but it
is systematic, and it is free to do correctly.
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import statistics
import subprocess
import threading
import time

SMI = "nvidia-smi"
DEFAULT_INTERVAL_MS = 100

# Fields asked of the device, in order. Kept together so the parser and the query cannot drift.
FIELDS = ("timestamp", "power.draw", "clocks.sm", "utilization.gpu", "memory.used")


@dataclasses.dataclass(frozen=True)
class Sample:
    seconds: float          # device timestamp, seconds since the epoch
    watts: float
    clock_mhz: float
    utilisation: float
    memory_mib: float


@dataclasses.dataclass(frozen=True)
class Energy:
    joules: float
    seconds: float
    samples: int
    mean_watts: float
    peak_watts: float
    min_watts: float
    # The gap between the largest and smallest interval actually observed. A sampler that stalled
    # produces a big number here, and a big number means the integral is resting on a guess about
    # what happened during the stall.
    worst_gap_seconds: float
    median_gap_seconds: float

    @property
    def stalled(self) -> bool:
        """True when some interval is far longer than the typical one."""
        if self.median_gap_seconds <= 0:
            return True
        return self.worst_gap_seconds > 5 * self.median_gap_seconds


class Stalled(RuntimeError):
    pass


def parse_line(line: str) -> Sample | None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(FIELDS):
        return None
    try:
        stamp = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f")
        return Sample(stamp.timestamp(), float(parts[1]), float(parts[2]),
                      float(parts[3]), float(parts[4]))
    except (ValueError, OverflowError):
        return None


def integrate(samples: list) -> Energy:
    """Trapezoid rule over the device's own timestamps.

    Fewer than two samples cannot bound an interval, so no energy is claimed. Returning zero
    would be worse than refusing: zero joules is a number a leaderboard would happily rank.
    """
    if len(samples) < 2:
        raise Stalled(f"{len(samples)} samples cannot define an interval, so no energy was "
                      f"measured")

    joules = 0.0
    gaps = []
    for before, after in itertools.pairwise(samples):
        gap = after.seconds - before.seconds
        if gap < 0:
            raise Stalled("the device timestamps went backwards")
        if gap == 0:
            continue
        gaps.append(gap)
        joules += (before.watts + after.watts) / 2.0 * gap

    if not gaps:
        raise Stalled("every sample carried the same timestamp, so no time passed")

    watts = [s.watts for s in samples]
    return Energy(
        joules=joules,
        seconds=samples[-1].seconds - samples[0].seconds,
        samples=len(samples),
        mean_watts=statistics.mean(watts),
        peak_watts=max(watts),
        min_watts=min(watts),
        worst_gap_seconds=max(gaps),
        median_gap_seconds=statistics.median(gaps),
    )


class Sampler:
    """One long-lived nvidia-smi, read on a thread, started and stopped around a workload."""

    def __init__(self, interval_ms: int = DEFAULT_INTERVAL_MS, command=None):
        self.interval_ms = interval_ms
        self.samples: list = []
        self.dropped = 0
        self._command = command or [
            SMI, f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits",
            "-lms", str(interval_ms),
        ]
        self._process = None
        self._thread = None
        self._stop = threading.Event()

    def _read(self):
        for line in self._process.stdout:
            if self._stop.is_set():
                break
            sample = parse_line(line)
            if sample is None:
                # Counted rather than ignored. nvidia-smi emits warnings on stdout in some
                # driver versions, and a sampler that silently skips them reports a shorter run
                # than happened.
                self.dropped += 1
            else:
                self.samples.append(sample)

    def __enter__(self):
        self._process = subprocess.Popen(self._command, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        if self._thread:
            self._thread.join(timeout=5)
        return False

    def energy(self) -> Energy:
        return integrate(self.samples)

    def slice(self, start_seconds: float, end_seconds: float) -> list:
        """The samples inside a window, with the endpoints kept.

        A window is defined by wall-clock instants recorded around the workload, and the samples
        nearest those instants sit just outside them. Dropping those would shorten every measured
        interval by up to one sampling period, which at 100 ms and a 20-second run is a 0.5%
        systematic undercount that no amount of repetition would reveal.
        """
        inside = [s for s in self.samples if start_seconds <= s.seconds <= end_seconds]
        before = [s for s in self.samples if s.seconds < start_seconds]
        after = [s for s in self.samples if s.seconds > end_seconds]
        if before:
            inside.insert(0, before[-1])
        if after:
            inside.append(after[0])
        return inside


def measure_sensor_period(seconds: float = 6.0, interval_ms: int = 50) -> dict:
    """How often the power reading actually changes, measured rather than assumed.

    Oversampling a sensor produces repeated values and a false sense of resolution. This counts
    plateaus of identical readings and divides, which is what justifies the sampling rate used
    everywhere else in this project.
    """
    process = subprocess.Popen(
        [SMI, "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", str(interval_ms)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    readings = []
    try:
        started = time.monotonic()
        for line in process.stdout:
            value = line.strip()
            if value:
                readings.append(value)
            if time.monotonic() - started >= seconds:
                break
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    if len(readings) < 4:
        raise Stalled(f"only {len(readings)} readings, which cannot show a plateau")
    plateaus = [len(list(group)) for _, group in itertools.groupby(readings)]
    return {
        "samples": len(readings),
        "interval_ms": interval_ms,
        "plateaus": len(plateaus),
        "period_ms": round(len(readings) * interval_ms / len(plateaus), 1),
        "longest_plateau": max(plateaus),
    }


def compute_processes() -> list:
    """What nvidia-smi says is using the GPU. On this machine it says nothing, and it is wrong.

    THIS IS NOT A CONTENTION CHECK and must never be used as one. Under WSL2 the compute-apps
    query returns an empty list even while the GPU sits at 96% utilisation drawing 371 W, which
    was measured here, not read somewhere. A guard built on this would have declared the machine
    quiet throughout and attributed somebody else's inference to whatever model was being scored.

    Kept because "the process list is empty" is worth recording next to a power trace that says
    otherwise, and because on a machine where it does work it names the culprit.
    """
    done = subprocess.run(
        [SMI, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=False)
    processes = []
    for line in done.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            try:
                processes.append({"pid": int(parts[0]), "name": parts[1],
                                  "memory_mib": float(parts[2])})
            except ValueError:
                continue
    return processes


# What counts as nobody else using the card, set from a measured distribution rather than picked.
# Sampled over 40 seconds with three models resident, the trace ran: p0 10.1 W, p10 10.4 W,
# median 23.6 W, p75 41.2 W, peak 360.6 W. So the real floor is about 10 W and anything above the
# low tens is work. An earlier threshold of 60 W was six times the floor and admitted windows at
# 59 W as "quiet", which is how a 77 W idle estimate got into a result.
QUIET_WATTS = 30.0
QUIET_UTILISATION = 5.0


def quiet_percentiles(samples: list, points=(0, 5, 25, 50, 75, 100)) -> dict:
    """The power distribution of only the samples that look idle.

    This is the population an idle floor should be read from. The low percentile of ALL samples is
    not it: during a run most samples are work, so the bottom of that distribution is the bottom of
    the work rather than the floor, and it came out at 25.9 W on a card whose quiet samples sit
    around 10 to 25 W. Isolating the quiet ones first states plainly which population the floor is
    the median of.
    """
    return percentiles([s for s in samples if looks_quiet(s)], points)


def percentiles(samples: list, points=(0, 5, 10, 25, 50, 75, 90, 100)) -> dict:
    """The shape of a power trace, which is what an idle floor should be read from.

    A single "quiet window" can still sit well above the floor while the card spins down, so a
    floor taken from one window is not a floor. The low percentile of a whole run is, because on a
    machine that is idle most of the time the bottom of the distribution IS the idle draw.
    """
    if not samples:
        return {}
    ordered = sorted(s.watts for s in samples)
    n = len(ordered)
    return {f"p{q}": round(ordered[min(n - 1, q * n // 100)], 2) for q in points}


def looks_quiet(sample: Sample) -> bool:
    return sample.watts < QUIET_WATTS and sample.utilisation <= QUIET_UTILISATION


def observe(seconds: float = 3.0, interval_ms: int = DEFAULT_INTERVAL_MS) -> dict:
    """Watch the card for a moment and report whether anything else is on it.

    Reported, never subtracted. A guess at how much of the draw belonged to somebody else is a
    guess, and a leaderboard built on one is a leaderboard of guesses. So a contended window is
    thrown away rather than corrected.
    """
    with Sampler(interval_ms=interval_ms) as sampler:
        time.sleep(seconds)
        samples = list(sampler.samples)
    if len(samples) < 2:
        raise Stalled(f"only {len(samples)} samples in {seconds}s, so the card was not observed")
    quiet = [s for s in samples if looks_quiet(s)]
    watts = [s.watts for s in samples]
    return {
        "samples": len(samples),
        "quiet_samples": len(quiet),
        "quiet_share": len(quiet) / len(samples),
        "median_watts": statistics.median(watts),
        "peak_watts": max(watts),
        "peak_utilisation": max(s.utilisation for s in samples),
        "memory_mib": statistics.median(s.memory_mib for s in samples),
        "processes_reported": compute_processes(),
        "busy": len(quiet) / len(samples) < 1.0,
    }


def wait_for_quiet(seconds: float = 2.0, timeout: float = 120.0,
                   interval_ms: int = DEFAULT_INTERVAL_MS) -> dict:
    """Block until the card has been continuously quiet for `seconds`, or give up.

    Returns the window that satisfied it. Raises on timeout rather than measuring anyway: a
    measurement taken during someone else's inference is not a noisy measurement of this model,
    it is a measurement of two things added together.
    """
    deadline = time.monotonic() + timeout
    with Sampler(interval_ms=interval_ms) as sampler:
        while time.monotonic() < deadline:
            time.sleep(0.25)
            run = []
            for sample in sampler.samples:
                run = run + [sample] if looks_quiet(sample) else []
                if len(run) >= 2 and run[-1].seconds - run[0].seconds >= seconds:
                    return {"quiet_seconds": run[-1].seconds - run[0].seconds,
                            "samples": len(run),
                            "median_watts": statistics.median(s.watts for s in run),
                            "waited": round(timeout - (deadline - time.monotonic()), 1)}
    raise Stalled(f"the GPU was not quiet for {seconds}s within {timeout}s, so nothing here "
                  f"could be attributed to one model")
