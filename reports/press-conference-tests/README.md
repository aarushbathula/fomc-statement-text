# Do prices move with the Chair's words, minute by minute?

Three tests on FOMC press conferences from April 2011 to December 2026. The tone [rule](rules.md)
was fixed before any text met any price. The rules for surprise and novelty were written after the
tone test had been run on the same conferences, but before either measure was built. All three tests
were run once. A code review then corrected how minutes without a new quote are treated, so all
three are run again (Change 3 in the [rules](rules.md)). **Both sets of results are withheld until
the data provider, Databento, permits publication,** because its licence restricts sharing anything
derived from its prices. Everything here comes from public transcripts, public labels or made-up
prices.

## The tests

Each sentence the Chair speaks is timed and scored. One-minute changes in 5-year Treasury futures
are then regressed on the scores of the same minute and the two before.

| Test | Asks | Passes if |
|---|---|---|
| Tone | Do prices fall on hawkish words? | effect negative, p < 0.05 |
| Surprise | Do prices fall on words more hawkish than the Chair's in the year before? | effect negative, p < 0.0167 |
| Novelty | Do prices move more, either way, on words unlike any in the year before? | effect positive, p < 0.0167 |

The p-value gives each conference the words of another one, 5,000 times. Press conferences share a
shape: a prepared opening, then questions. An ordinary interval can mistake that shape for an effect
of the words, and [one of the unit tests](../../tests/test_press_conference_tests.py) shows it doing
so.

## Can the scores read the Chair?

Each score had to pass a check without prices before its test could run.

| Score | Check | Result | |
|---|---|---:|---|
| Tone, word counts | rank labelled hawkish above dovish sentences, AUC of 0.70 or more | 0.675 [0.593, 0.754] | **fail** |
| Tone, ChronoBERT trained further | the same, with a 97.5% interval as the second attempt | 0.715 [0.622, 0.800] | pass |
| Surprise | higher when the rate decision is tighter than the year before | ρ = 0.33, p = 0.0008 | pass |
| Novelty | higher when the written statement was rewritten more | ρ = 0.27, p = 0.004 | pass |

The tone pass is narrow: 0.70 is well inside the interval. No labelled sentence is later than 2022, so
the scores for 2023 to 2026 are unchecked.

## A fault in a public dataset

The years in the hand-labelled files of [Trillion Dollar
Words](https://github.com/gtfintechlab/fomc-hawkish-dovish) do not belong to the sentences beside
them (commit `9864698`). Of the 299 press-conference sentences found in exactly one transcript, the
stated year is right for 10%, about what chance gives. Training on "earlier" sentences by those
years lets a model see the future. Here each press-conference sentence takes the date of its
transcript, and the labelled speeches, which could not be dated, are not used.

## Limits

- New relative to the last year of press conferences is not the same as unexpected. Speeches and data
  in between also move expectations.
- Only the scheduled start is known, so words can be up to about two minutes off the prices.
- The three tests share one sample, which is why the last two face a stricter bar.
- Annotators labelled the sentences in 2022 to 2025 and may have known what followed.
- The code asks for quotes in 45 of the 60 minutes separately for each contract. The rules set that
  minimum for the 2-year only, and were not updated when the main outcome became the 5-year.
- The second scorer was trained with a 10% learning-rate warm-up, weight decay of 0.01 and gradient
  clipping, which the rules do not mention.
- No script here reproduces the list of 14 dropped sentences, which the rules do not mention, the count of
  299 dated sentences and its 10%, or the false-alarm rates in the rules.

## Files

| File | Contents |
|---|---|
| [`rules.md`](rules.md) | the rules, their changes and the check results, in order |
| [`sentence_scores.csv`](sentence_scores.csv) | 31,192 sentences by the Chair: time in seconds from the first word, length and scores, no text |
| [`price_windows.csv`](price_windows.csv) | scheduled start of each conference, and its price window from 45 minutes before to 100 after |
| [`dropped_labels.txt`](dropped_labels.txt) | digests of 14 labelled sentences left out because they repeat FOMC statements or staff drafts |

## Reproduce

```bash
python scripts/build_press_conferences.py             # transcripts and timings
python scripts/score_press_conferences.py words       # the scorer that failed
for y in 2011 2015 2019 2023; do python scripts/score_press_conferences.py train $y; done
python scripts/score_press_conferences.py check
python scripts/score_press_conferences.py measure
# needs a Databento key; shows the cost first
uv run --no-project --python 3.12 --with databento scripts/buy_press_conference_prices.py
python scripts/run_press_conference_tests.py
```

Training four models takes a little over an hour on four CPU cores and may differ slightly between
machines.

## Data

| Source | Use | Terms |
|---|---|---|
| Press-conference transcripts and recordings, Federal Reserve Board | scored and timed; no text committed | public domain |
| [World Central Banks](https://huggingface.co/datasets/gtfintechlab/all_annotated_sentences_25000) (gtfintechlab, 2025) | trains the scorers, without its FOMC minutes; not committed | CC BY-NC-SA 4.0 |
| Trillion Dollar Words (Shah, Paturi and Chava, 2023) | trains and checks the scorers; not committed | CC BY-NC 4.0 |
| ChronoBERT (He, Lv, Manela and Wu, 2025) | base of the second scorer | MIT |
| CME futures quotes from [Databento](https://databento.com) | the tests; not committed | internal use only |
