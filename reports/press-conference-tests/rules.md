# Rules for the press-conference tests

These rules were written on 23 December 2026, each part before the step it governs. The wording was
edited later that day, after the tests had been run, to read more plainly. No rule, threshold,
number or date changed. The
[wording before that edit](https://github.com/aarushbathula/fomc-statement-text/blob/36ff1d7/reports/press-conference-tests/rules.md)
is in the history.

This page also leaves out three things that the working notes contained, because Databento's licence
restricts sharing anything derived from its prices. One sentence is marked as withheld, one reference
to the outcome of the tone test is made neutral, and the results at the end of each part are omitted.
File names refer to the working folder of the day.

## Part 1. Tone

Do prices move, minute by minute, with the Chair's words? This part was written before any
press-conference score was compared with any price.

### What was already known

- The 70-minute market moves published by the San Francisco Fed for all 97 conferences.
- Prices for the eight 2026 conferences, used only to check that they reproduce those moves.
- The scorer below had failed an earlier test on whole statements (0.61 against a bar of 0.70) and
  reached 0.74 on held-out Fed sentences.

### Sample

The 94 scheduled conferences with timed transcripts. 14 June 2023 and 15 March 2020 have no usable
timing, and 3 March 2020 was unscheduled. A conference is dropped if it has 2-year futures quotes in
fewer than 45 of its first 60 minutes.

### Score

The scorer is the word-sequence model from the stance work, unchanged: logistic regression on 1- and
2-word sequences, with the penalty chosen there. It trains on outside labelled sentences dated before
the conference's year.

A sentence scores P(hawkish) − P(dovish). Only the Chair's sentences count. The conference's average
score is subtracted, so talking more does not count as being more hawkish. A minute's score is the
sum over the sentences that start in it.

### Check on the scorer

The scorer is tested on hand-labelled press-conference sentences from years it did not train on. It
must rank hawkish above dovish sentences with an AUC of at least 0.70, and the 95% interval must lie
above 0.50 (resampling conferences, 5,000 draws). If it fails, the market test is not run.

### Market test

Take minutes 1 to 60 after the scheduled start. Regress the one-minute change in the 2-year Treasury
futures midpoint (in basis points of price) on the score of the same minute and the two before, with
a constant for each conference. Three minutes cover a start up to 90 seconds late plus reaction time.
The result is one number, the sum of the three coefficients. Hawkish words should lower the price.

For the p-value, each conference is given the scores of a different, randomly drawn conference,
5,000 times. The two-sided p-value is the share of draws at least as far from zero. The comparison
then keeps the usual shape of a conference, such as the prepared opening.

The test passes if p < 0.05 and the sum is negative. Anything else is reported as no detectable
effect, with a 95% interval that resamples conferences.

### Secondary results

These are reported beside the main result and cannot turn a failure into a pass.

- 5-year, 10-year and S&P 500 futures.
- The prepared opening and the questions separately.
- Out of sample: from 2016, predict each conference with coefficients from earlier ones only.
- Without 18 September 2024 and 17 September 2025, which Databento marks as degraded.
- Scores two and five minutes after the price change, which should show nothing.

### Limits

The exact start time is not known. The labels were written in 2022 to 2025 by people who may have
known what followed. A pass shows that prices move with the words, not that anyone could have traded
on them.

### Change 1: dates of the labelled sentences

Made on 23 December 2026, before the scorer's check was computed and before any price was used. The
rule above was not changed (SHA-256 of the original working file:
76bdf8d2d688ef4542def90229db1e520975c9b07654d5a790a71e26b98d1903).

The year column in the Trillion Dollar Words hand-labelled files does not belong to the sentences
beside it. Of 299 press-conference sentences found in exactly one transcript, the stated year is right
for 10%, about what chance gives. Speeches mention the pandemic under 1998 and 2005. Training "only on
earlier sentences" by these years would let the scorer see the future.

So each labelled press-conference sentence takes the date of the transcript it is found in, and those
not found in exactly one are dropped. The labelled speeches are dropped, because their dates cannot be
recovered here. The World Central Banks sentences stay: every mention of covid in them is dated 2020
or later. The penalty stays as it was, although it was chosen using the faulty years. The check, the
test and the thresholds do not change.

### Result of the first check

23 December 2026. AUC 0.675 [0.593, 0.754], on 58 hawkish and 95 dovish sentences from 61
conferences. The bar was 0.70, so **the scorer fails and the market test is not run with it.** No
conference text has been compared with minute prices.

### Second scorer

Fixed on 23 December 2026, before it was trained, but knowing that the first scorer reached 0.675. The
first result stands and is reported beside this one.

The second scorer is ChronoBERT, a language model with yearly editions that stop at a given date. It is
trained further on the same labelled sentences: World Central Banks without FOMC minutes, plus
press-conference sentences with corrected dates. There are four models, so that none sees the period
it scores.

| Scores | ChronoBERT edition | Trains on labels up to |
|---|---|---|
| 2011-2014 | end of 2010 | 2010 |
| 2015-2018 | end of 2014 | 2014 |
| 2019-2022 | end of 2018 | 2018 |
| 2023-2026 | end of 2022 | 2022 |

There is one setting, chosen now and not tuned: three classes (neutral and irrelevant together), two
passes over the data, a learning rate of 3e-5 falling to zero, batches of 32, at most 96 tokens, and
seed 0.

The check uses the same sentences and needs an AUC of at least 0.70. Because this is the second
attempt, the interval above 0.50 must be a 97.5% one and not a 95% one. A third attempt would need new
labelled sentences, not another model.

The main outcome changes to 5-year Treasury futures. [Withheld: one sentence on how the 2-year
contract trades, computed from Databento prices.] The 2-year moves to the secondary results. This was
decided from price behaviour alone. Nothing else changes.

### Change 2: the p-value

Made on 23 December 2026, before the second check and before any text met any price.

The p-value now compares t-statistics, clustered by conference, across the swapped draws and not the
raw sums. On made-up prices with no effect, where volatility differed between conferences, the raw
version rejected slightly too often: 6.8% at the 5% level and 13.3% at the 10% level, in 400 trials.

### Result of the second check

23 December 2026. AUC 0.715, 97.5% interval [0.622, 0.800], on the same 153 sentences. The bar was 0.70
with the interval above 0.50, so **the scorer passes and the market test runs once with these scores**
(`chair_scores.csv`). The pass is narrow. No labelled sentence is later than 2022, so the 2023-2026
scores are unchecked.

## Part 2. Surprise and novelty

Do prices move with what is new in the Chair's words? This part was written on 23 December 2026, after
the tone test was run and before either measure below was built or compared with any price.

These are the second and third tests on the same 94 conferences, so each needs p < 0.05 / 3 = 0.0167.
The tone result is always reported with them. If both fail, testing on this sample stops.

### What counts as new

The comparison is with the Chair's sentences in all press conferences of the previous 365 days,
whoever was Chair. A conference needs at least three of those, so the earliest ones drop out.
Sentences under six words are ignored. Similarity is the cosine between 1- and 2-word sequences,
weighted by rarity (TF-IDF) in the previous year's sentences only.

### Test A: direction

A sentence's expected score is the average hawkish score of the ten most similar earlier sentences,
weighted by similarity. If all similarities are zero, it is the plain average of the previous year.
The sentence's surprise is its own score minus the expected score.

The rest is the tone test unchanged: conference average removed, summed by minute, 5-year Treasury
futures, the same minute and the two before, and a p-value from swapping conferences. The test passes
if the sum is negative.

### Test B: novelty

A sentence's novelty is one minus its highest similarity to any earlier sentence. A minute's novelty is
the average over its sentences, weighted by words. A minute with none takes the conference's average.

The outcome is the size of the one-minute change in 5-year futures, whatever its sign, divided by the
conference's average size. The three minutes and the swapping are the same. The test passes if the sum
is positive.

### Checks before any price

Each check needs a one-sided p < 0.05 (Spearman, 10,000 permutations). A test whose check fails is not
run.

- A: a conference's average surprise should be higher when the rate decision that day was tighter than
  the average decision at the previous year's conferences.
- B: a conference's average novelty should be higher when that day's written statement differed more
  from the previous statement (one minus TF-IDF cosine, already published in the repository).

### Secondary results

These are reported beside the tests and cannot turn a failure into a pass: 2-year, 10-year and S&P 500
futures; questions only; without the two degraded days; scores two and five minutes after the price
change.

### Limits

New relative to the last year's press conferences is not the same as unexpected. Speeches and data in
between also move expectations. The scorer behind test A passed its own check narrowly and changes
edition in 2015, 2019 and 2023, so surprises in those years partly reflect the change of model.

### Results of the checks

23 December 2026, before any price. A: rho +0.334, p = 0.0008, 91 conferences. B: rho +0.268,
p = 0.0040, 91 conferences. **Both pass, so both tests run once.**

On made-up prices both tests found planted effects. With no effect they gave false alarms 3.3% (A) and
5.7% (B) of the time at the 5% level, in 300 trials each.

### Change 3: minutes without a quote

Made on 23 December 2026, after the three tests had been run once.

Code review found that a minute without a price record was treated as missing. Databento writes no
record when the best bid and offer do not change, so the last quote still stands and the change is
zero. The code now does that. The 45-minute minimum still counts recorded quotes only. All three tests
are run again with this one correction, and both sets of results will be reported. Nothing else
changes.
