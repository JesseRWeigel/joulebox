"""Tests for the three decisions that determine the ranking.

Each is a place where a defensible-looking choice produces a different leaderboard, so each is
tested against a fixture built to make the choices disagree.
"""
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import analyse


def attempt(task_id, repeat, joules, seconds=1.0, correct=True, tokens=10):
    return {"task_id": task_id, "repeat": repeat, "correct": correct, "joules": joules,
            "seconds": seconds, "mean_watts": joules / seconds, "peak_watts": 400.0,
            "samples": 12, "stalled": False, "thin": False, "quiet_start": True,
            "quiet_watts": None, "min_watts": 10.0, "window_seconds": seconds,
            "answer": "x", "prompt_eval_count": 5, "eval_count": tokens}


def run(model, attempts, idle=30.0):
    """A synthetic run. The idle floor arrives the way real ones do: as a power percentile.

    The fixture originally supplied the floor through before/after observations, which is where
    the real code used to read it. That source was wrong on a shared card, so both the code and
    this fixture now use the run's own power distribution.
    """
    return {"model": model, "repeats": 3, "attempts": attempts,
            # The floor arrives as the median of samples CLASSIFIED IDLE, which is the population
            # the question is about. The all-samples percentiles are supplied too and are
            # deliberately much higher, so a fixture cannot pass by reading the wrong one.
            "quiet_percentiles": {"p0": idle - 2, "p50": idle, "p100": idle + 2},
            "power_percentiles": {"p0": idle - 1, "p5": idle * 2, "p50": idle * 8},
            "gpu_before": {"median_watts": idle * 3}, "gpu_after": {"median_watts": idle * 3},
            "warmup_joules": 100.0}


class TheMinimumIsTheEstimator(unittest.TestCase):
    """Interference only ever adds power, so the mean is biased upward and the minimum is not."""

    def test_one_contaminated_repeat_does_not_set_the_figure(self):
        attempts = [attempt("a1", 0, 100.0), attempt("a1", 1, 100.0), attempt("a1", 2, 900.0)]
        table = analyse.per_task(run("m", attempts))
        self.assertEqual(table["a1"]["joules_min"], 100.0)
        self.assertAlmostEqual(table["a1"]["joules_mean"], 366.6666, places=3)

    def test_the_gap_between_the_estimators_is_published_as_contention(self):
        attempts = [attempt("a1", 0, 100.0), attempt("a1", 1, 100.0), attempt("a1", 2, 900.0)]
        summary = analyse.summarise(run("m", attempts))
        self.assertAlmostEqual(summary["contention_joules"], 266.7, places=1)
        self.assertGreater(summary["contention_share"], 0.7)

    def test_a_clean_run_reports_no_contention(self):
        attempts = [attempt("a1", i, 100.0) for i in range(3)]
        self.assertAlmostEqual(analyse.summarise(run("m", attempts))["contention_joules"], 0.0)


class CorrectMeansCorrectEveryTime(unittest.TestCase):
    def test_a_model_that_flips_is_not_counted_correct(self):
        """At temperature 0, flipping on the same prompt is not reliability, it is luck."""
        attempts = [attempt("a1", 0, 100.0, correct=True),
                    attempt("a1", 1, 100.0, correct=False),
                    attempt("a1", 2, 100.0, correct=True)]
        table = analyse.per_task(run("m", attempts))
        self.assertFalse(table["a1"]["correct"])
        self.assertEqual(table["a1"]["correct_runs"], 2)

    def test_consistently_correct_counts(self):
        attempts = [attempt("a1", i, 100.0, correct=True) for i in range(3)]
        self.assertTrue(analyse.per_task(run("m", attempts))["a1"]["correct"])


class GrossAndNetAreBothReported(unittest.TestCase):
    def test_net_subtracts_the_idle_floor_over_the_same_duration(self):
        attempts = [attempt("a1", i, 100.0, seconds=2.0) for i in range(3)]
        summary = analyse.summarise(run("m", attempts, idle=30.0))
        self.assertAlmostEqual(summary["gross_joules"], 100.0, places=3)
        # 100 J minus 30 W over the 2 s the energy was integrated across.
        self.assertAlmostEqual(summary["net_joules"], 40.0, places=3)

    def test_net_never_goes_below_zero(self):
        """A window quieter than the measured floor is a floor that was too high, not negative work."""
        attempts = [attempt("a1", i, 10.0, seconds=2.0) for i in range(3)]
        self.assertGreaterEqual(analyse.summarise(run("m", attempts, idle=30.0))["net_joules"], 0.0)

    def test_the_floor_is_the_median_of_the_samples_that_were_idle(self):
        """Three definitions were tried. This pins which one survived and why the others did not.

        A quiet WINDOW read 59.5 W on a card whose idle samples sat near 10 W, because a window
        can sit above the floor while the card spins down. The low percentile of EVERY sample read
        25.9 W, which is the bottom of the work rather than the floor, because during a run most
        samples are work. The median of the samples classified idle is neither.
        """
        data = run("m", [attempt("a1", i, 100.0) for i in range(3)], idle=27.8)
        data["gpu_before"]["median_watts"] = 77.0
        for a in data["attempts"]:
            a["quiet_watts"] = 59.5
        self.assertEqual(analyse.idle_watts(data), 27.8)

    def test_the_all_samples_percentile_is_not_the_source(self):
        data = run("m", [attempt("a1", i, 100.0) for i in range(3)], idle=27.8)
        data["power_percentiles"]["p5"] = 999.0
        self.assertEqual(analyse.idle_watts(data), 27.8)

    def test_it_falls_back_to_the_quietest_verified_window(self):
        data = run("m", [attempt("a1", i, 100.0) for i in range(3)])
        del data["quiet_percentiles"]; del data["power_percentiles"]
        for i, a in enumerate(data["attempts"]):
            a["quiet_watts"] = 40.0 + i * 10
        self.assertEqual(analyse.idle_watts(data), 40.0)

    def test_it_falls_back_to_the_window_minima(self):
        data = run("m", [attempt("a1", i, 100.0) for i in range(3)])
        del data["quiet_percentiles"]; del data["power_percentiles"]
        for a in data["attempts"]:
            a["quiet_watts"] = None
            a["min_watts"] = 12.0
        self.assertEqual(analyse.idle_watts(data), 12.0)

    def test_a_run_with_nothing_at_all_falls_back_to_the_stated_constant(self):
        data = run("m", [attempt("a1", i, 100.0) for i in range(3)])
        del data["quiet_percentiles"]; del data["power_percentiles"]
        for a in data["attempts"]:
            a["quiet_watts"] = None
            a["min_watts"] = None
        self.assertEqual(analyse.idle_watts(data), analyse.FALLBACK_IDLE_WATTS)

    def test_the_before_and_after_observations_are_no_longer_the_source(self):
        """They were, and on a shared card both caught somebody else's inference."""
        data = run("m", [attempt("a1", i, 100.0) for i in range(3)], idle=10.0)
        data["gpu_before"]["median_watts"] = 500.0
        data["gpu_after"]["median_watts"] = 500.0
        self.assertEqual(analyse.idle_watts(data), 10.0)


class ZeroCorrectIsUndefinedAndNotWorst(unittest.TestCase):
    def test_a_model_that_answered_nothing_correctly_has_no_figure(self):
        attempts = [attempt("a1", i, 100.0, correct=False) for i in range(3)]
        summary = analyse.summarise(run("m", attempts))
        self.assertTrue(summary["undefined"])
        self.assertIsNone(summary["joules_per_correct_net"])

    def test_it_is_left_out_of_the_ranking_rather_than_placed_last(self):
        good = run("good", [attempt("a1", i, 100.0, correct=True) for i in range(3)])
        bad = run("bad", [attempt("a1", i, 100.0, correct=False) for i in range(3)])
        board = analyse.leaderboard([good, bad])
        self.assertEqual([r["model"] for r in board["ranked"]], ["good"])
        self.assertEqual([r["model"] for r in board["undefined"]], ["bad"])


class TheHeadlineQuestionIsAnsweredFromTheData(unittest.TestCase):
    SIZES = {"small": 2_000_000_000, "big": 20_000_000_000}

    def test_it_reports_when_the_biggest_is_not_the_most_efficient(self):
        small = run("small", [attempt("a1", i, 50.0, correct=True) for i in range(3)])
        big = run("big", [attempt("a1", i, 500.0, correct=True) for i in range(3)])
        answer = analyse.biggest_model_question([small, big], self.SIZES)
        self.assertTrue(answer["answerable"])
        self.assertEqual(answer["biggest"], "big")
        self.assertEqual(answer["most_efficient"], "small")
        self.assertFalse(answer["biggest_is_most_efficient"])

    def test_it_reports_when_the_biggest_IS_the_most_efficient(self):
        """The tidy answer is not assumed. If the big model wins, that is the finding."""
        small = run("small", [attempt("a1", i, 50.0, correct=False) for i in range(3)]
                    + [attempt("a2", i, 50.0, correct=True) for i in range(3)])
        big = run("big", [attempt("a1", i, 60.0, correct=True) for i in range(3)]
                  + [attempt("a2", i, 60.0, correct=True) for i in range(3)])
        answer = analyse.biggest_model_question([small, big], self.SIZES)
        self.assertEqual(answer["most_efficient"], "big")
        self.assertTrue(answer["biggest_is_most_efficient"])

    def test_one_model_cannot_answer_the_question(self):
        only = run("small", [attempt("a1", i, 50.0, correct=True) for i in range(3)])
        answer = analyse.biggest_model_question([only], self.SIZES)
        self.assertFalse(answer["answerable"])

    def test_efficiency_and_accuracy_are_reported_separately(self):
        """A model can be the most accurate and the least efficient at once."""
        small = run("small", [attempt("a1", i, 10.0, correct=True) for i in range(3)]
                    + [attempt("a2", i, 10.0, correct=False) for i in range(3)])
        big = run("big", [attempt("a1", i, 500.0, correct=True) for i in range(3)]
                  + [attempt("a2", i, 500.0, correct=True) for i in range(3)])
        answer = analyse.biggest_model_question([small, big], self.SIZES)
        self.assertEqual(answer["most_accurate"], "big")
        self.assertEqual(answer["most_efficient"], "small")


if __name__ == "__main__":
    unittest.main()
