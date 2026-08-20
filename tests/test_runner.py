"""Tests for the collection side, which no fingerprint over recorded data can reach.

Everything here changes how FUTURE runs would be measured, so none of it moves a hash taken over
runs already recorded. The sabotage suite scores these under its dormant rule, which means these
tests are the only thing standing between a silent change in collection and a leaderboard that
looks identical while measuring something else.
"""
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import power, runner, tasks


class FakeSampler:
    """Enough of a Sampler for run_task: a fixed trace and a slice that returns it."""
    interval_ms = 100

    def __init__(self, watts=200.0, seconds=1.0, step=0.1):
        n = max(2, int(seconds / step) + 1)
        self.samples = [power.Sample(1000.0 + i * step, watts, 2000.0, 90.0, 5000.0)
                        for i in range(n)]

    def slice(self, start, end):
        return self.samples


def stub(monkey, answer="The answer is 7512.", tokens=12):
    """Replace the network and the quiet-wait so run_task is exercised without a GPU."""
    monkey["post"] = runner._post
    monkey["wait"] = power.wait_for_quiet
    monkey["time"] = runner.time.sleep
    runner._post = lambda path, body, timeout=600: {
        "response": answer, "prompt_eval_count": 5, "eval_count": tokens}
    power.wait_for_quiet = lambda **kw: {"median_watts": 28.0, "quiet_seconds": 2.0,
                                         "samples": 20, "waited": 0.1}
    runner.time.sleep = lambda seconds: None


def restore(monkey):
    runner._post = monkey["post"]
    power.wait_for_quiet = monkey["wait"]
    runner.time.sleep = monkey["time"]


class AThinWindowIsFlagged(unittest.TestCase):
    """An integral over three gaps is coarse, and a reader has to be told which rows those are."""

    def test_a_short_window_is_thin(self):
        monkey = {}
        stub(monkey)
        try:
            attempt = runner.run_task(tasks.BY_ID["a1"], "fake", FakeSampler(seconds=0.2),
                                      {}, repeat=0)
        finally:
            restore(monkey)
        self.assertLess(attempt.samples, 6)
        self.assertTrue(attempt.thin)

    def test_a_long_window_is_not_thin(self):
        monkey = {}
        stub(monkey)
        try:
            attempt = runner.run_task(tasks.BY_ID["a1"], "fake", FakeSampler(seconds=3.0),
                                      {}, repeat=0)
        finally:
            restore(monkey)
        self.assertGreaterEqual(attempt.samples, 6)
        self.assertFalse(attempt.thin)


class AContendedStartIsRecorded(unittest.TestCase):
    def test_a_quiet_start_is_recorded_with_the_power_it_saw(self):
        monkey = {}
        stub(monkey)
        try:
            attempt = runner.run_task(tasks.BY_ID["a1"], "fake", FakeSampler(), {}, repeat=0)
        finally:
            restore(monkey)
        self.assertTrue(attempt.quiet_start)
        self.assertEqual(attempt.quiet_watts, 28.0)

    def test_a_card_that_never_went_quiet_is_recorded_as_such(self):
        """And the attempt still happens: aborting would measure nothing at all."""
        monkey = {}
        stub(monkey)

        def never_quiet(**kw):
            raise power.Stalled("busy")
        power.wait_for_quiet = never_quiet
        try:
            attempt = runner.run_task(tasks.BY_ID["a1"], "fake", FakeSampler(), {}, repeat=0)
        finally:
            restore(monkey)
        self.assertFalse(attempt.quiet_start)
        self.assertIsNone(attempt.quiet_watts)
        self.assertGreater(attempt.joules, 0)


class TheWholeAnswerIsStored(unittest.TestCase):
    """The stored answer is the evidence for the verdict beside it.

    It is also the input the verdict is re-derived from on load, so a truncated one cannot be
    re-graded when the grading rule changes, which it did.
    """

    def test_a_long_answer_is_not_truncated(self):
        long_answer = "Working. " * 200 + "The answer is 7512."
        monkey = {}
        stub(monkey, answer=long_answer)
        try:
            attempt = runner.run_task(tasks.BY_ID["a1"], "fake", FakeSampler(), {}, repeat=0)
        finally:
            restore(monkey)
        self.assertEqual(attempt.answer, long_answer)
        self.assertTrue(attempt.correct)


class ItRefusesToEvictAModelItDidNotLoad(unittest.TestCase):
    """Ollama makes room by unloading, silently. On a shared machine that breaks what was running."""

    def test_a_model_that_does_not_fit_is_refused(self):
        saved = runner.fits_alongside
        runner.fits_alongside = lambda model, headroom_mib=1500.0: {
            "fits": False, "reason": "needs more than is free", "needed_mib": 99999.0,
            "free_mib": 1.0}
        try:
            with self.assertRaises(runner.Blocked):
                runner.run_model("something-enormous", repeats=1)
        finally:
            runner.fits_alongside = saved

    def test_the_refusal_says_why(self):
        saved = runner.fits_alongside
        runner.fits_alongside = lambda model, headroom_mib=1500.0: {
            "fits": False, "reason": "would evict a model this project did not load",
            "needed_mib": 1.0, "free_mib": 0.0}
        try:
            with self.assertRaisesRegex(runner.Blocked, "did not load"):
                runner.run_model("something-enormous", repeats=1)
        finally:
            runner.fits_alongside = saved

    def test_a_resident_model_always_fits(self):
        saved = runner.resident
        runner.resident = lambda: [{"name": "already-here", "bytes": 1, "vram_bytes": 1}]
        try:
            self.assertTrue(runner.fits_alongside("already-here")["fits"])
        finally:
            runner.resident = saved


class TheWarmUpIsNotAMeasurement(unittest.TestCase):
    """The first call loads the model, and load energy answers a different question."""

    def test_the_warm_attempt_is_excluded_from_the_recorded_attempts(self):
        monkey = {}
        stub(monkey)
        saved_fits, saved_resident, saved_observe, saved_sampler = (
            runner.fits_alongside, runner.resident, power.observe, power.Sampler)
        runner.fits_alongside = lambda model, headroom_mib=1500.0: {"fits": True, "reason": ""}
        runner.resident = lambda: []
        power.observe = lambda **kw: {"median_watts": 28.0, "busy": False}
        power.Sampler = lambda *a, **kw: _ContextSampler()
        saved_period = power.measure_sensor_period
        power.measure_sensor_period = lambda **kw: {"period_ms": 89.0}
        saved_percentiles = power.percentiles
        try:
            result = runner.run_model("fake", repeats=2,
                                      task_list=[tasks.BY_ID["a1"], tasks.BY_ID["t3"]])
        finally:
            restore(monkey)
            (runner.fits_alongside, runner.resident, power.observe, power.Sampler) = (
                saved_fits, saved_resident, saved_observe, saved_sampler)
            power.measure_sensor_period = saved_period
            power.percentiles = saved_percentiles

        self.assertEqual(len(result["attempts"]), 4, "2 tasks x 2 repeats, warm-up excluded")
        self.assertNotIn(-1, [a["repeat"] for a in result["attempts"]])
        self.assertGreater(result["warmup_joules"], 0)


class _ContextSampler(FakeSampler):
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    @property
    def dropped(self): return 0


if __name__ == "__main__":
    unittest.main()
