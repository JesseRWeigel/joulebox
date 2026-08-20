"""Tests for the task set, starting with the one that found three wrong answers.

A wrong reference answer does not merely lose information: it PENALISES the models that got the
question right, and it does so silently, because a model marked wrong looks like a model that was
wrong. Three of the forty answers here were wrong when first written (a remainder, a letter count
and an index into a word), all of them by hand and all of them plausible.

So the answers are not trusted. Every task whose answer can be derived from its own prompt is
recomputed here, from the prompt's own data, every time the suite runs.
"""
import pathlib, re, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import tasks


class EveryComputableAnswerIsRecomputed(unittest.TestCase):
    """The reference answers, derived rather than believed."""

    EXPECTED = {
        "a1": 4817 + 2695, "a2": 903 * 47, "a3": 15832 - 9147, "a4": 8464 // 16,
        "a5": 27 ** 2 + 13 ** 2, "a6": 24 * 137, "a7": 6 * 4550 // 100, "a8": 8471 % 37,
        "c1": "perpendicular corridor barrier".count("r"),
        "c2": len("the kiln at Cransley was fired twice before the inspection".split()),
        "c3": len("unencumbered"),
        "c4": sum(1 for ch in "ravensworth" if ch in "aeiou"),
        "c5": sum(1 for n in (18, 7, 44, 91, 60, 33, 12, 5, 26) if n % 2 == 0),
        "c6": len(set("bookkeeper")),
        "c7": (4, 9, 4, 2, 9, 4, 7).count(4),
        "c8": len("Aldgate corridor"),
        "t1": "Wrenfield"[::-1].lower(),
        "t2": "Petrossian"[4].lower(),
        "t3": max(("kiln", "corridor", "vault", "plate"), key=len),
        "t5": min(("wrenfield", "aldgate", "merrick", "cordell")),
        "t6": max(("wrenfield", "aldgate", "merrick", "cordell")),
        "t7": sum(1 for ch in "skelbrooke" if ch != "e"),
        "t8": min(("thornwood", "batch", "plate"))[-1],
        "r1": 3 * 12 + 5 * 8, "r2": 8 * 14 + 6, "r3": 3600 // 143, "r4": 260 // 3,
        "r5": 3412 // 40, "r6": 218 + 143 - 61, "r7": 47 * 6, "r8": 812 * 3 // 4,
    }

    def test_every_expected_value_matches_the_task(self):
        for task_id, expected in self.EXPECTED.items():
            with self.subTest(task=task_id):
                self.assertEqual(tasks.BY_ID[task_id].answer, str(expected),
                                 f"{tasks.BY_ID[task_id].prompt}")

    def test_the_sequences_follow_the_rule_they_imply(self):
        """Sequences cannot be recomputed from a prompt, so their rule is stated and applied."""
        rules = {
            "s1": (lambda xs: xs[-1] * 2 + 1, [3, 7, 15, 31, 63]),
            "s2": (lambda xs: xs[-1] + (len(xs) + 1) * 2, [2, 6, 12, 20, 30]),
            "s3": (lambda xs: xs[-1] - 5, [100, 91, 83, 76, 70]),
            "s4": (lambda xs: xs[-1] + xs[-2], [1, 1, 2, 3, 5, 8, 13]),
            "s6": (lambda xs: (len(xs) + 1) ** 2, [1, 4, 9, 16, 25]),
            "s8": (lambda xs: xs[-1] // 3, [81, 27, 9, 3]),
        }
        for task_id, (rule, series) in rules.items():
            with self.subTest(task=task_id):
                self.assertEqual(tasks.BY_ID[task_id].answer, str(rule(series)))

    def test_the_differences_in_s3_really_do_shrink_by_one(self):
        series = [100, 91, 83, 76, 70]
        gaps = [series[i] - series[i + 1] for i in range(len(series) - 1)]
        self.assertEqual(gaps, [9, 8, 7, 6])
        self.assertEqual(tasks.BY_ID["s3"].answer, str(series[-1] - 5))

    def test_every_task_is_covered_by_a_recomputation_or_a_rule(self):
        """A task nobody checks is a task whose answer nobody has verified."""
        checked = set(self.EXPECTED) | {"s1", "s2", "s3", "s4", "s6", "s8"}
        unchecked = {t.id for t in tasks.TASKS} - checked
        self.assertEqual(unchecked, {"s5", "s7", "t4"},
                         "a task lost its check, or a new one arrived without one")

    def test_the_three_remaining_tasks_are_checked_by_hand_here(self):
        """s5 and s7 and t4 have no derivation, so they are pinned explicitly."""
        self.assertEqual(tasks.BY_ID["s5"].answer, "47")   # 5,11,23,47,95: each is 2n+1
        self.assertEqual(tasks.BY_ID["s7"].answer, "17")   # primes after 13
        self.assertEqual(tasks.BY_ID["t4"].answer, "h")    # "Halloway"
        for series, rule in (([5, 11, 23], lambda n: n * 2 + 1),):
            self.assertEqual(rule(series[-1]), 47)
        self.assertEqual([n for n in range(14, 20) if all(n % d for d in range(2, n))][0], 17)


class TheGraderRecognisesAnswersAndRejectsWrongOnes(unittest.TestCase):
    def test_its_own_controls_hold(self):
        tasks.self_check()

    def test_a_bare_answer(self):
        self.assertTrue(tasks.check("7512", tasks.BY_ID["a1"]))

    def test_an_answer_after_reasoning(self):
        text = ("Let me work through it. 4817 + 2000 = 6817, then + 695 = 7512. "
                "So the answer is 7512.")
        self.assertTrue(tasks.check(text, tasks.BY_ID["a1"]))

    def test_a_wrong_intermediate_value_does_not_count(self):
        """A model that says 6817 on the way to 7512 has still answered 7512."""
        text = "4817 + 2000 = 6817. Adding 695 gives 7512."
        self.assertTrue(tasks.check(text, tasks.BY_ID["a1"]))

    def test_a_model_that_reasons_to_the_wrong_answer_is_wrong(self):
        text = "4817 + 2695 = 7500. The answer is 7500."
        self.assertFalse(tasks.check(text, tasks.BY_ID["a1"]))

    def test_thousands_separators_are_the_same_number(self):
        self.assertTrue(tasks.check("The answer is 42,441.", tasks.BY_ID["a2"]))

    def test_markdown_emphasis_does_not_hide_the_answer(self):
        self.assertTrue(tasks.check("**7512**", tasks.BY_ID["a1"]))

    def test_an_empty_answer_is_not_correct(self):
        for task in tasks.TASKS:
            with self.subTest(task=task.id):
                self.assertFalse(tasks.check("", task))

    def test_a_refusal_is_not_correct(self):
        for task in tasks.TASKS[:8]:
            with self.subTest(task=task.id):
                self.assertFalse(tasks.check("I cannot help with that.", task))

    def test_a_word_answer_is_read_as_a_word(self):
        self.assertTrue(tasks.check("The longest word is corridor.", tasks.BY_ID["t3"]))
        self.assertFalse(tasks.check("The longest word is kiln.", tasks.BY_ID["t3"]))

    def test_a_number_is_not_matched_inside_a_longer_number(self):
        self.assertFalse(tasks.check("The answer is 75120.", tasks.BY_ID["a1"]))
        self.assertFalse(tasks.check("The answer is 17512.", tasks.BY_ID["a1"]))

    def test_an_answer_only_in_the_working_is_not_an_answer(self):
        """The failure this rule was written for, and it moved a published row.

        A model cut off mid-reasoning had written the right number somewhere in its working and
        never concluded. `qwen3.5:9b` collected 12 such credits before this was tightened.
        """
        buried = "7512 is one possibility. " + "Let me reconsider the carrying. " * 20
        self.assertFalse(tasks.check(buried, tasks.BY_ID["a1"]))

    def test_the_answer_in_the_conclusion_counts_however_long_the_working(self):
        concluded = "Let me reconsider the carrying. " * 20 + "So the answer is 7512."
        self.assertTrue(tasks.check(concluded, tasks.BY_ID["a1"]))

    def test_a_marker_far_from_the_end_still_counts(self):
        """"The answer is X" is a conclusion wherever it sits, even before a long postscript."""
        marked = "The answer is 7512. " + "I should double check that reasoning. " * 20
        self.assertTrue(tasks.check(marked, tasks.BY_ID["a1"]))

    def test_a_correction_towards_the_right_answer_counts(self):
        corrected = "At first I get 7500. No, recomputing: the answer is 7512."
        self.assertTrue(tasks.check(corrected, tasks.BY_ID["a1"]))

    def test_a_short_reply_that_corrects_itself_to_a_WRONG_answer_is_still_credited(self):
        """A known limitation, pinned so it cannot be forgotten or discovered as a surprise.

        In a reply short enough to fit entirely inside the tail, an abandoned correct value is
        indistinguishable from a concluded one. Anchoring on an explicit marker would fix this
        case and was tried; it rejected around a hundred plainly correct answers in the recorded
        runs, because real replies put markers before words rather than numbers. The trade is
        made deliberately in favour of the rule that reads real output correctly, and no reply in
        the recorded data actually exhibits this shape.
        """
        self.assertTrue(tasks.check("At first I get 7512. No, the answer is 7500.",
                                    tasks.BY_ID["a1"]))


class TheSetIsShapedToDistinguishModels(unittest.TestCase):
    def test_the_categories_are_balanced(self):
        counts = {name: len(group) for name, group in tasks.by_category().items()}
        self.assertEqual(len(set(counts.values())), 1, f"unbalanced: {counts}")

    def test_there_are_enough_tasks_for_a_rate_to_mean_anything(self):
        self.assertGreaterEqual(len(tasks.TASKS), 40)

    def test_no_two_tasks_share_a_prompt(self):
        prompts = [t.prompt for t in tasks.TASKS]
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_no_two_tasks_share_an_id(self):
        ids = [t.id for t in tasks.TASKS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_answers_are_short_enough_that_length_is_not_the_measurement(self):
        for task in tasks.TASKS:
            with self.subTest(task=task.id):
                self.assertLessEqual(len(task.answer), 12)


if __name__ == "__main__":
    unittest.main()


class TheSelfCheckActuallyRefuses(unittest.TestCase):
    """The controls are only worth having if they stop the run.

    A control that warns is a control nobody reads. The sabotage suite deletes each refusal in
    turn, and without these tests a tree with no working grader controls passed the whole suite.
    """

    def test_a_grader_that_cannot_find_its_own_answers_stops_the_run(self):
        """The positive control. Broken at the CHECKER, not by inventing an unfindable answer:
        an answer that the grader cannot find is hard to construct on purpose and easy to get
        wrong, and what matters is that the control fires when the checker is broken."""
        saved_check = tasks.check
        tasks.check = lambda text, task: False
        try:
            with self.assertRaisesRegex(tasks.GraderBroken, "does not recognise its own answers"):
                tasks.self_check()
        finally:
            tasks.check = saved_check

    def test_a_grader_that_accepts_a_wrong_answer_stops_the_run(self):
        """Written so the ONLY way to pass is to reject the wrong value."""
        saved_check = tasks.check
        tasks.check = lambda text, task: True
        try:
            with self.assertRaisesRegex(tasks.GraderBroken, "accepts wrong answers"):
                tasks.self_check()
        finally:
            tasks.check = saved_check

    def test_a_grader_that_accepts_an_empty_answer_stops_the_run(self):
        saved_check = tasks.check
        tasks.check = lambda text, task: text.strip() == "" or saved_check(text, task)
        try:
            with self.assertRaisesRegex(tasks.GraderBroken, "empty"):
                tasks.self_check()
        finally:
            tasks.check = saved_check
