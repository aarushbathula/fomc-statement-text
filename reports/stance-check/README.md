# Can a language model tell a hawkish statement from a dovish one?

A little, but not enough to trust. Both models did better than chance and fell below the bar I had
set, so neither attempt went on to market prices.

Before each meeting, Fed staff wrote several versions of the statement, ordered by how easy or tight
the policy was. A model that reads stance should score the tightest version above the easiest. I
counted how often it did. Guessing gives 0.50. The pass mark, set before scoring, was 0.70 with an
interval above 0.50. The 0.70 was a judgement call, not an established standard.

| Attempt | Model | Meetings | Score | Interval | |
|---|---|---:|---:|---|---|
| First | ChronoBERT | 91 (2008 to 2020) | 0.66 | [0.55, 0.77] | below the bar |
| Second | ChronoBERT | 91 (2008 to 2020) | 0.60 | [0.52, 0.69] | below the bar |
| Second | DatedGPT | 53 (2014 to 2020) | 0.64 | [0.53, 0.75] | below the bar |

Both models are trained only on text from before a cutoff year, and I used the edition that ends
before each meeting. They learned stance from other central banks' labelled sentences, also from
earlier years. The announced rate change was removed from the text.

The first attempt also asked ChronoBERT to rank statements coded as tighter above those coded as
looser. It was right 57% of the time (22 tighter, 31 looser). That is below the same bar, and with
so few meetings it cannot be told apart from guessing.

I made the second attempt after seeing the first fall short. It removes the effect of a draft's
length, adds DatedGPT, and uses 97.5% intervals because it tries two models. The first used 95%. It
was also to use new hand codes, but no model got that far.

Two corrections came after I had seen scores. The first run used word counts and scored 0.76 on the
drafts and 0.61 on the codes, but some of its labels had the wrong year, so it had learned from
later text. Without those labels ChronoBERT was the better reader, so it replaced word counts. Later
I fixed errors in reading the drafts, which moved scores by 0.02 or less.

With 53 meetings, a model that is right 75% of the time would still miss the mark nearly one time in
four. So the result does not rule out a useful reader. It says these scores are not enough to trust
one.

## Reproduce

[`check_stance.py`](../../scripts/check_stance.py) writes [`results.csv`](results.csv). Its first
lines give the commands. The choice of model and penalty, made on labelled sentences from FOMC
minutes, is not in the script.

The drafts come from the Federal Reserve Board's Bluebooks and Tealbooks, which are in the public
domain. [`draft_sources.csv`](draft_sources.csv) lists all 94 meetings. Three are left out because
they have no single easiest or no tightest draft. The labels are from [World Central
Banks](https://huggingface.co/datasets/gtfintechlab/all_annotated_sentences_25000) (CC BY-NC-SA
4.0). [DatedGPT](https://huggingface.co/datedgpt)'s model pages state no licence. Doh, Song and Yang
(2026) used such drafts to measure tone earlier. Papers for both models and the labels are in the
[references](../../docs/references.md).
