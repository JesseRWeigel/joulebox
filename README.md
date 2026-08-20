# joulebox

Joules per correct answer: what it costs in energy for a local model to solve a problem, rather
than how fast it answers.

Catalog task: `EVAL-002`. One of a public catalog of build ideas:
https://github.com/JesseRWeigel/722-things-to-build

**[The leaderboard and the conditions it was taken in →](https://jesserweigel.github.io/joulebox/)**

Python 3.10 or later. Standard library only. Needs `nvidia-smi` and a local Ollama to reproduce;
reading the results needs neither, because every run is committed with its raw power trace.

## The result

| model | VRAM | correct | net J | joules per correct answer | tokens |
|---|---|---|---|---|---|
| `llama3.2:3b` | 6.0 GB | 27/40 (68%) | 330 | **12.2** | 2,747 |
| `gemma4:e4b` | 3.4 GB | 37/40 (93%) | 3,067 | **82.9** | 4,564 |
| `gpt-oss:20b` | 12.9 GB | **38/40 (95%)** | 5,060 | **133.2** | 7,550 |
| `qwen3.5:9b` | 6.6 GB | 30/40 (75%) | 11,220 | **374.0** | 7,666 |

**The catalog asks whether the biggest model is ever the most energy-efficient per solved problem.
Here it is not.** `gpt-oss:20b` is the most accurate and costs **10.9 times** the joules per correct
answer of the cheapest model that can answer at all.

**Energy per correct answer is not monotonic in size, and not even close.** The order above is
3B, 4B-effective, 20B, 9B. `qwen3.5:9b` is half the size of `gpt-oss:20b` and spends **2.6 times**
as much energy per problem it gets right. Anyone reaching for a smaller model to save power would
have picked it over the 20B and been badly wrong.

**Cheapest is not best.** `llama3.2:3b` wins the metric while answering fewer than seven questions
in ten, so most of what you want is simply not available at that price. The interesting row is
`gemma4:e4b`: within one answer of the largest model, for **62%** of its energy and a quarter of
its VRAM. Joules per correct answer says nothing about whether a model can do the job at all, and
the accuracy column has to be read beside it.

The token counts explain most but not all of it. `qwen3.5:9b` and `gpt-oss:20b` emit almost exactly
the same number of tokens (7,666 against 7,550) and differ by 2.8 times in energy, so what a token
costs varies as much between models as how many of them get written.

### The grader was crediting answers that were never given

Worth stating beside the table, because it moved one of its rows. The check for a correct answer
originally accepted the answer appearing ANYWHERE in the output. That is a much more generous claim
than it looks, and it has a shape: it only rewards models that write a lot.

`qwen3.5:9b` hit the 512-token cap on **15 of its 120 attempts and was marked correct on 12 of
them**. Cut off mid-reasoning, it had written the right number somewhere in its working and run out
of tokens without ever concluding. The rule is now anchored to the conclusion, either the last 200
characters or immediately after a marker like "the answer is". Six of that model's attempt-level
verdicts changed, taking it from 32 correct to 30. **No other model was affected at all**, which is
the point: the leniency was paying out in proportion to how much a model reasons, and reasoning is
the thing this project exists to price.

## The measurement

```
energy = ∫ P dt
```

Everything difficult is in the distance between that and a number a leaderboard prints. Four things
were measured before any code was written, because each one set the design:

**There is no hardware energy counter on this driver.** `total_energy_consumption` is not a field
`nvidia-smi` will answer, so the energy here is integrated from samples and is an estimate. A
machine with the counter would need almost none of this and would be more accurate.

**The power sensor updates about every 89 ms.** Sampled at 50 ms the readings arrive in identical
pairs: 60 samples contained 33 distinct plateaus. Sampling faster than about 100 ms adds no
information, which is what justifies the rate rather than assuming it.

**One `nvidia-smi` call costs about 32 ms to spawn**, so sampling by repeated invocation spends a
third of every interval on process startup. One long-lived process is used instead.

**Timestamps come from the device.** Python reading a pipe is subject to scheduling, and an
interval wrong by 20 ms is an energy figure wrong by 20 ms of power.

Integration is trapezoidal over those device timestamps. Rectangular summing assumes power was
constant across each gap and biases the total toward whichever end the sample came from.

## Measuring on a card that is not yours

The GPU this was built on runs somebody else's work: an agent swarm driving a 20B model through the
same Ollama. Over 45 seconds it was idle 61% of the time with bursts to 371 W and 96% utilisation.
Waiting for the machine to be free was not an option, and neither was stopping somebody else's
system to take a benchmark.

**`nvidia-smi --query-compute-apps` returns an empty list on WSL2 while the card draws 371 W at 96%
utilisation.** That was measured here, not read somewhere. Any contention guard built on the
process list would have declared the machine quiet for the entire run and attributed somebody
else's inference to whatever model was being scored. Contention has to be read from the power
signal itself.

**Contention is one-sided.** Another process can only ADD power to a window; it cannot subtract. So
across repeats of a task the MINIMUM is the least contaminated estimate, and the mean is dragged
upward by exactly the runs that were interfered with. Every task is scored on its minimum, and the
gap to the mean is published as a contention figure rather than hidden.

Nothing is ever corrected by subtracting an estimate of the other process's draw. That number is
not knowable from outside, and a leaderboard resting on it would be a leaderboard of guesses.

**It will not evict a model it did not load.** Ollama unloads a resident model to make room,
silently. Doing that here would break the system already running, so a model that does not fit in
free VRAM is skipped and recorded as skipped.

## Three decisions that change the ranking

Each is made explicitly and both sides are published.

**Minimum or mean over repeats.** The ranking uses the minimum, for the reason above.

**Gross or net of idle.** A card sitting at 28 W draws that whether or not it computes anything, so
a slower model accumulates idle draw for doing nothing. GROSS is what the socket paid. NET
subtracts the measured idle draw over the same span and is what the work cost. The ranking uses
net; both are shown.

**Zero correct answers.** Joules per correct answer is undefined, not infinite and not worst. Such
a model is reported as undefined and left out of the ranking, because ranking it last would imply
it was inefficient rather than unable.

## The idle floor, which took three attempts

This is the number that decides every net figure, and two reasonable-looking definitions were
wrong in opposite directions.

| definition | reading | why it is wrong |
|---|---|---|
| median of a verified-quiet 1.5 s window | 59.5 W | a window sits above the floor while the card spins down |
| 5th percentile of every sample in the run | 25.9 W | during a run most samples are work, so that is the bottom of the work |
| **median of the samples classified idle** | **~28 W** | the population the question is about |

Used with observations taken before and after the run, the first definition gave a **77 W** floor on
a card whose idle samples sit between 10 and 28 W. Subtracting it erased the signal: a complete
120-attempt run collapsed to 3 joules and **0.1 joules per correct answer**, which is exactly the
kind of number that looks precise enough to publish.

## The tasks

Forty tasks in five equal categories, every instance invented, graded mechanically and never by a
model. A judge model would double the energy being measured and would itself need measuring, and a
grader that is generous costs nothing to run while inflating every score invisibly.

Models may reason as long as they like; the checker reads the last answer-shaped thing in the
output. Thinking longer costs energy, and that is the point of the measurement.

**Three of the forty reference answers were wrong when first written** — a remainder, a letter
count, and an index into a word. A wrong reference answer does not merely lose information, it
marks as wrong the models that got the question right. Every answer that can be derived from its
own prompt is now recomputed from that prompt on every test run.

## Verifying it

```
bash scripts/verify.sh
```

- **84 unit tests**, including the integral against closed forms it cannot have been fitted to.
- **A sabotage suite** of 29 attacks under three gates: each must apply, must move the measured
  fingerprint, and must then be caught.
- **An independent recomputation** that imports nothing from the package, re-grades every stored
  answer with a checker written from scratch, and cross-checks the integrator.
- **The full raw power trace is published** with every run. A measurement project that keeps its
  raw data to itself is asking to be believed rather than checked, and the floor above — the number
  that was wrong twice — is re-derivable by anyone from those rows.

Two things the independent checker found:

**A threading race.** The sampler appends on a separate thread, so slicing the instant a request
returned could find no sample after the window and silently integrate over a shorter span than the
work took. Three attempts reported joules implying 16 W across windows whose own samples averaged
27 W. Fixing it exposed a second version of the same confusion: the integral and the wall clock
measure different spans, and dividing one by the other yields a power that matches neither.

**The checker itself was wrong once.** It compared a time-weighted trapezoid against an unweighted
mean of the same samples, which diverge legitimately whenever the sampling cadence is uneven, and
both attempts it flagged were windows the package had already marked stalled. It now checks that
the implied average power lies inside the window's own range, which is true of any correct integral
over those samples and of nothing else.

## Status

`bash scripts/verify.sh`, exit code 0. Pasted whole, from the run that produced it:

```text

== 1. python, standard library only
   python 3.12.3, standard library only
   PASS

== 2. unit tests
   Ran 84 tests
   OK
   PASS

== 3. the test count claimed in the README is the count that exists
   the README says 84 unit tests and the suite ran 84
   PASS

== 4. the integral agrees with closed forms it cannot have been fitted to
   3 traces integrate to their exact closed forms
   PASS

== 5. the grader's controls, positive and negative
   40 tasks: every answer recognised, no wrong answer accepted, no empty answer accepted
   PASS

== 6. every reference answer is recomputed from its own prompt
   Ran 5 tests in 0.000s
   PASS

== 7. the measurement is deterministic and does not track the working directory
   FINGERPRINT c5d5373433a04937b3ebbf57fdd0782b7155ae0dba2debfcdedfa3a8ceea7620
   identical across two runs and from a copy under a different name
   PASS

== 8. sabotage suite, three gates and a null control
     caught       the idle floor is read from every sample instead of the idle ones (output moved)
     caught       a model that answered nothing is ranked last instead of undefined (dormant)
     caught       the conclusion stops being the end of the reply (output moved)
   SABOTAGE SUITE PASSED
   PASS

== 9. independent recomputation, importing nothing from the package
      the trapezoid rule, reimplemented here, agrees with two closed forms
      480 answers re-graded by a plain token search: 480 agree, 0 disagree
      gemma4:e4b: 5 of 120 windows had their sampling cadence degrade, and are flagged
      gpt-oss:20b: 3 of 120 windows had their sampling cadence degrade, and are flagged
      llama3.2:3b: 2 of 120 windows had their sampling cadence degrade, and are flagged
      qwen3.5:9b: 9 of 120 windows had their sampling cadence degrade, and are flagged
      4 run(s), 480 attempts recomputed
   INDEPENDENT CHECK PASSED
   PASS

== 10. the independent checker refuses every dependent probe
   6 probes behave
   PASS

== 11. the idle floor is never above the lowest reading it is subtracted from
   4 run(s): every idle floor sits at or below the quietest reading measured
   PASS

== 12. privacy scan with planted controls
      positive control: all 9 planted values were found
      negative control: 3 clean strings produced nothing
      29 published files scanned for 10 patterns
   PRIVACY SCAN PASSED
   PASS

== 13. the published page is not stale
      the page matches the recorded runs exactly (4 ranked, 0 undefined)
   PASS

== 14. the README's headline is the one the data supports
   biggest gpt-oss:20b, most efficient llama3.2:3b, biggest_is_most_efficient=False, and the README names both
   PASS

== 15. the README is finished and carries this script's own success line
   15158 chars, 0 problem(s)
   PASS

== 16. verify did not modify the tree it was verifying
   the tree is byte identical to before this ran
   PASS

VERIFY PASSED: joulebox, 16 of 16 steps
```

## Unfinished

- **Four models, all that fit.** The card was holding somebody else's 20B model throughout, so
  anything that would have evicted it was skipped and recorded as skipped. A machine with the GPU
  to itself would measure the whole installed set.
- **One model shares more than the card.** The swarm running alongside this uses `gpt-oss:20b`,
  which is also the largest model measured here, and llama.cpp batches concurrent requests to the
  SAME model into one forward pass. For that model the other work is not merely sharing the GPU,
  it is inside the same inference, and no power trace can separate the two. Its contention figure
  is the highest in the table and its energy should be read as an upper bound. The other three
  models were not in use by anything else, so for them contention is another process on the card
  rather than another request in the batch.

- **Sub-second answers are measured coarsely.** At 100 ms sampling against a sensor that updates
  every 89 ms, an answer taking a fifth of a second is integrated over a window up to two sampling
  periods longer than it took. That overstates the energy of fast answers, so it biases against
  small models: a small model winning is a conservative result.
- **`wait_for_quiet` spawns a fresh `nvidia-smi` per attempt** rather than reusing the running
  sampler, which is most of the wall-clock cost of a run. It is left as it is because the committed
  code has to be the code that produced the committed data.
- **The sampler's cadence degrades under heavy load.** Those windows are flagged rather than
  dropped, and the minimum-across-repeats estimator usually out-votes them, but a stalled window's
  energy rests on a guess about what happened during the gap.
- **One machine, one card, one driver.** Every number here is an RTX 5090 under WSL2. The method
  should carry; the values will not.

## License

MIT.
