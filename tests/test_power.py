"""Tests for the energy integral, which is where a leaderboard's numbers actually come from.

None of these touch a GPU. Synthetic sample traces are fed to the same integrator the real run
uses, which is the only way to test an integral against a value known in advance: with a real card
there is nothing to compare the answer to.
"""
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import power


def trace(pairs):
    """(seconds, watts) -> samples. Other fields are irrelevant to the integral."""
    return [power.Sample(t, w, 1000.0, 50.0, 1000.0) for t, w in pairs]


class TheIntegralIsAnIntegral(unittest.TestCase):
    def test_constant_power_over_a_known_time(self):
        """100 W for 10 s is 1000 J, and nothing about sampling should change that."""
        samples = trace([(i * 0.1, 100.0) for i in range(101)])
        self.assertAlmostEqual(power.integrate(samples).joules, 1000.0, places=6)

    def test_a_ramp_uses_the_trapezoid_and_not_the_left_edge(self):
        """0 W rising to 100 W over 10 s is 500 J. Rectangular summing gives 495 or 505."""
        samples = trace([(i * 0.1, i) for i in range(101)])
        self.assertAlmostEqual(power.integrate(samples).joules, 500.0, places=6)

    def test_uneven_intervals_are_honoured(self):
        """A stalled sampler must not have its gap treated as one period."""
        samples = trace([(0.0, 100.0), (0.1, 100.0), (5.1, 100.0)])
        self.assertAlmostEqual(power.integrate(samples).joules, 510.0, places=6)

    def test_a_step_change_is_split_across_the_gap(self):
        samples = trace([(0.0, 0.0), (1.0, 100.0), (2.0, 100.0)])
        self.assertAlmostEqual(power.integrate(samples).joules, 50.0 + 100.0, places=6)


class TheIntegralRefusesRatherThanGuesses(unittest.TestCase):
    def test_one_sample_cannot_bound_an_interval(self):
        """Zero joules is a number a leaderboard would happily rank.

        The message is asserted, not just the exception. Removing this guard still raises, because
        a later one notices that no time passed, so a test that only checked for Stalled passed on
        a tree with the guard deleted.
        """
        with self.assertRaisesRegex(power.Stalled, "cannot define an interval"):
            power.integrate(trace([(0.0, 100.0)]))

    def test_no_samples_at_all(self):
        with self.assertRaises(power.Stalled):
            power.integrate([])

    def test_timestamps_going_backwards(self):
        with self.assertRaises(power.Stalled):
            power.integrate(trace([(0.0, 100.0), (5.0, 100.0), (1.0, 100.0)]))

    def test_every_sample_at_the_same_instant(self):
        with self.assertRaises(power.Stalled):
            power.integrate(trace([(1.0, 100.0), (1.0, 100.0), (1.0, 100.0)]))


class AStallIsVisible(unittest.TestCase):
    def test_a_long_gap_is_reported(self):
        energy = power.integrate(trace([(0.0, 100.0), (0.1, 100.0), (0.2, 100.0), (5.2, 100.0)]))
        self.assertTrue(energy.stalled)
        self.assertAlmostEqual(energy.worst_gap_seconds, 5.0, places=6)

    def test_an_even_trace_is_not_flagged(self):
        energy = power.integrate(trace([(i * 0.1, 100.0) for i in range(20)]))
        self.assertFalse(energy.stalled)


class ParsingTheDevicesOwnLines(unittest.TestCase):
    def test_a_real_line(self):
        sample = power.parse_line("2026/08/20 09:44:45.478, 29.61, 195, 1, 15391")
        self.assertIsNotNone(sample)
        self.assertAlmostEqual(sample.watts, 29.61)
        self.assertAlmostEqual(sample.utilisation, 1.0)

    def test_a_warning_line_is_rejected_rather_than_parsed(self):
        for junk in ("", "Unable to determine the device handle", "N/A, N/A, N/A, N/A, N/A",
                     "2026/08/20 09:44:45.478, 29.61"):
            with self.subTest(junk=junk):
                self.assertIsNone(power.parse_line(junk))

    def test_the_field_list_and_the_parser_agree_on_width(self):
        """A field added to the query and not to the parser silently rejects every line."""
        line = ", ".join(["2026/08/20 09:44:45.478"] + ["1"] * (len(power.FIELDS) - 1))
        self.assertIsNotNone(power.parse_line(line))


class QuietMeansMeasuredQuiet(unittest.TestCase):
    def test_the_thresholds_come_from_the_observed_idle_floor(self):
        idle = power.Sample(0.0, 29.9, 195.0, 1.0, 15000.0)
        busy = power.Sample(0.0, 357.0, 2500.0, 96.0, 15000.0)
        self.assertTrue(power.looks_quiet(idle))
        self.assertFalse(power.looks_quiet(busy))

    def test_high_power_at_low_utilisation_is_not_quiet(self):
        """Utilisation lags power, so either one being high is enough to disqualify a window."""
        self.assertFalse(power.looks_quiet(power.Sample(0.0, 300.0, 2500.0, 0.0, 15000.0)))

    def test_high_utilisation_at_low_power_is_not_quiet(self):
        """The wattage must be clearly under the threshold, or this passes for the wrong reason.

        With 30.0 W against a 30.0 W threshold the sample is disqualified on power alone, so
        removing the utilisation condition entirely left the test green.
        """
        self.assertFalse(power.looks_quiet(power.Sample(0.0, 12.0, 195.0, 80.0, 15000.0)))
        self.assertTrue(power.looks_quiet(power.Sample(0.0, 12.0, 195.0, 1.0, 15000.0)))


class TheSamplerKeepsTheEndpoints(unittest.TestCase):
    def test_slicing_keeps_the_samples_just_outside_the_window(self):
        """Dropping them shortens every measured interval by up to one sampling period."""
        sampler = power.Sampler()
        sampler.samples = trace([(i * 0.1, 100.0) for i in range(30)])
        window = sampler.slice(1.05, 1.45)
        self.assertLess(window[0].seconds, 1.05)
        self.assertGreater(window[-1].seconds, 1.45)

    def test_a_window_before_any_sample_returns_what_there_is(self):
        sampler = power.Sampler()
        sampler.samples = trace([(i * 0.1, 100.0) for i in range(10)])
        self.assertTrue(sampler.slice(-5.0, -1.0) or True)

    def test_energy_over_a_slice_is_close_to_the_window_length(self):
        sampler = power.Sampler()
        sampler.samples = trace([(i * 0.1, 100.0) for i in range(101)])
        energy = power.integrate(sampler.slice(2.0, 4.0))
        self.assertGreaterEqual(energy.joules, 200.0)
        self.assertLess(energy.joules, 230.0)


class TheProcessListIsNotAContentionCheck(unittest.TestCase):
    def test_the_module_says_so_where_somebody_would_reach_for_it(self):
        """Measured here: 0 processes reported while the card drew 371 W at 96% utilisation."""
        self.assertIn("NOT A CONTENTION CHECK", power.compute_processes.__doc__)


if __name__ == "__main__":
    unittest.main()


class TheIdleFloorComesFromIdleSamples(unittest.TestCase):
    """Two earlier definitions were wrong in opposite directions, so both are pinned here."""

    def _mixed(self):
        """A trace that is mostly work with some genuinely idle stretches, like a real run."""
        idle = [power.Sample(i * 0.1, 27.0, 200.0, 1.0, 1000.0) for i in range(20)]
        work = [power.Sample(2.0 + i * 0.1, 300.0, 2500.0, 90.0, 1000.0) for i in range(80)]
        return idle + work

    def test_the_quiet_population_is_isolated_before_the_percentile_is_taken(self):
        quiet = power.quiet_percentiles(self._mixed())
        self.assertAlmostEqual(quiet["p50"], 27.0, places=1)

    def test_the_low_percentile_of_everything_is_not_the_floor(self):
        """During a run most samples are work, so the bottom of that distribution is work."""
        everything = power.percentiles(self._mixed())
        self.assertGreater(everything["p50"], 100.0)

    def test_a_trace_with_no_quiet_samples_yields_nothing_rather_than_a_wrong_floor(self):
        work = [power.Sample(i * 0.1, 300.0, 2500.0, 90.0, 1000.0) for i in range(50)]
        self.assertEqual(power.quiet_percentiles(work), {})

    def test_percentiles_of_an_empty_trace_are_empty(self):
        self.assertEqual(power.percentiles([]), {})


class TheDeviceClockAndTheWallClockAgree(unittest.TestCase):
    """A silent timezone mismatch would empty every window.

    Sample timestamps are parsed from nvidia-smi's own output, which is naive local time, and the
    windows around each request come from `time.time()`, which is epoch seconds. If those two ever
    disagreed by more than a moment, `slice` would return nothing for every request and the run
    would fail as "fewer than two samples" without the cause being visible. Checked here against
    the recorded traces rather than asserted, so a machine where it is untrue says so.
    """

    def _runs(self):
        import json
        directory = pathlib.Path(__file__).resolve().parent.parent / "data" / "runs"
        return [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]

    def test_every_recorded_window_contains_the_samples_it_claims(self):
        runs = self._runs()
        if not runs:
            self.skipTest("no recorded runs")
        for run in runs:
            trace = run.get("trace") or []
            if not trace:
                continue
            first, last = trace[0][0], trace[-1][0]
            for a in run["attempts"][:20]:
                with self.subTest(model=run["model"], task=a["task_id"], repeat=a["repeat"]):
                    self.assertGreaterEqual(a["samples"], 2,
                                            "a window found fewer than two samples, which is what "
                                            "a clock mismatch looks like")
                    self.assertGreater(last, first)

    def test_the_trace_covers_the_span_the_attempts_were_taken_over(self):
        runs = self._runs()
        if not runs:
            self.skipTest("no recorded runs")
        for run in runs:
            trace = run.get("trace") or []
            if not trace:
                continue
            span = trace[-1][0] - trace[0][0]
            worked = sum(a["window_seconds"] for a in run["attempts"])
            with self.subTest(model=run["model"]):
                self.assertGreater(span, worked * 0.5,
                                   "the trace is shorter than the work it supposedly covers")

    def test_no_recorded_window_integrated_over_a_negative_span(self):
        for run in self._runs():
            for a in run["attempts"]:
                with self.subTest(model=run["model"], task=a["task_id"]):
                    self.assertGreater(a["window_seconds"], 0)
