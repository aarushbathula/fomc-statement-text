# fomc-statement-text

Once you know what the Fed decided, does the wording of its statement help you predict how
markets react? In this test it did not. That is weaker than it sounds, because the test would
usually miss a moderate effect.

The reaction studied is the path surprise of Gürkaynak, Sack and Swanson (2005): the part of the
move in short-term interest-rate futures, in a short window around the statement, that concerns
later rates and not today's decision.

For each of 166 scheduled meetings from 2006 to 2026, two forecasts of the path surprise are made.
One uses the decision alone. The other also uses the statement text. Both learn only from earlier
meetings. If the text helps, the second forecast should have the smaller error.

The text enters in six ways, one at a time. ΔR² is the fall in squared error from adding the text,
as a share of the squared error from always guessing the historical mean. A positive number means
the text helped.

| Text measure | ΔR² | 95% interval | Largest cut in RMSE the interval allows |
|---|---:|---:|---:|
| ChronoBERT, a language model trained only on earlier text | −0.026 | [−0.081, 0.026] | 0.2 bp |
| TF-IDF, weighted word counts | +0.016 | [−0.041, 0.084] | 0.6 bp |
| LDA topics | +0.054 | [−0.057, 0.146] | 1.1 bp |
| Revival, old phrases that return | −0.022 | [−0.074, 0.019] | 0.1 bp |
| Novelty, phrases that are new | +0.005 | [−0.027, 0.036] | 0.3 bp |
| ModernBERT, trained on text from after the sample | −0.014 | [−0.063, 0.041] | |

Every interval includes zero. The decision-only forecast has an RMSE of 12.9 bp, and the historical
mean has 13.7 bp. So the decision itself helps only a little (R² = 0.111), and the text adds nothing
that can be told apart from zero.

ModernBERT is there as a check. It has read text written after the meetings, so it could know how
things turned out. It does not beat ChronoBERT by a detectable amount.

![ΔR² with 95% intervals for TF-IDF, revival and novelty, all designs and targets](reports/fomc-baseline-replacement/delta_r2.png)

- [Research note](docs/note.md): the study in short
- [Detailed results](docs/results.md): sample, settings, every table, and variations on the design
- [Design audit](reports/design-audit/README.md): how much the test could have seen
- [Stance check](reports/stance-check/README.md): ChronoBERT and DatedGPT read some stance, better than chance but below the bar
- [Reproduce](docs/reproduce.md): commands, run times and checks
- [References](docs/references.md): papers behind the models, data and methods

## How strong is the evidence?

Three facts from the [design audit](reports/design-audit/README.md) matter here.

First, the six measures are crude summaries. Each statement announces the rate decision, yet no
measure recovers the rate change from the text (out-of-sample R² at most 0.06). Counting every word
and word pair does recover it (0.64), but those counts do not improve the forecast either.

Second, 166 meetings are few. In simulations where the text was made to explain 10% of the
remaining variance, the TF-IDF interval rose above zero only 9% of the time.

Third, the Clark–West test, which has more power, gives weak evidence of a signal (p = 0.04 for
TF-IDF and 0.05 for LDA, against a simulated null). Neither survives a correction for testing six
measures.

The intervals therefore limit how much these particular forecasts improve. They do not measure how
much information the statements contain. Other language models, nonlinear models and other market
moves are outside this test.

One other language model, DatedGPT, was tried separately on a different task: telling the Fed's
tight draft statements from its easy ones. It did [better than chance, but below the
bar](reports/stance-check/README.md) (0.64, where guessing gives 0.50 and the pass mark was 0.70),
so it was not tested on market moves.

## Timeline

The design was committed after the first results had been seen.

| Date (UTC) | Event |
|---|---|
| 29 Nov 2026, 14:11 | GSS surprises merged with the phrase measures (`merged_fomc.csv`) |
| 29 Nov 2026, 15:59 | Rate, guidance and stance controls built; stance directions drafted by an LLM |
| 29 Nov 2026, 16:00 | Mean path surprise tabulated by stance code |
| 29 Nov 2026, 16:08–16:38 | First full run of `config_fomc.yaml`: all six measures, both targets, and a wider penalty grid |
| 2 Dec 2026, 02:06 | `config_fomc.yaml` first committed (`114dab2`) |
| 2 Dec 2026, 02:20 | First committed results (`7b0afa3`), TF-IDF and phrase measures only |
| 21 Dec 2026 | Review of the stance codes; 2015-12-16 revised from ambiguous to tighter, reported as post-hoc design (d) |

The TF-IDF, revival and novelty estimates of 29 November equal those reported here to the third
decimal, which suggests that the design did not change between that run and the commit. The working
files of 29 November were not kept, so this cannot be shown directly. `config_fomc.yaml` has not
changed since 2 December (SHA-256
`f2a6a94294b66c9f041e741b2a63371d3e376fab145074a10e80ba8f4b85d262`).

A [forward test](docs/forward-test.md) on the scheduled meetings of 2027 and 2028 applies the same
design, frozen in advance.

## Controls

The decision-only forecast uses more than the rate change. It also uses a code for whether the
Committee's guidance about future rates changed, and in which direction. The controls are built by
[`fomc_phrases/src/fomc_phrases/controls.py`](fomc_phrases/src/fomc_phrases/controls.py).

| Control | Construction | Information used |
|---|---|---|
| `rate_change_bps` | regex on the announced target, differenced from the previous statement and checked against the stated move | the statement and earlier statements |
| `guidance_regime` → `guidance_change` | match to one of 61 regex patterns defining guidance regimes; 1 when the regime differs from the previous statement's | the statement and earlier statements; the patterns were written with the full sample in view |
| `stance_change` | direction (tighter / looser / ambiguous) of each of the 66 regime changes, with a one-line note, in [`guidance_transitions.csv`](fomc_phrases/data/manual/guidance_transitions.csv) | one pass by an LLM from the wording of each statement and its predecessor, then one pass manually by myself. |

The direction codes carry hindsight. The LLM that drafted them had been trained on later text. It
was not shown any surprise values, but the surprises were in the same file. The codes were
tabulated against the path surprise straight afterwards. My pass came after all results
were seen and changed one code: 2015-12-16, from ambiguous to tighter
([`stance_revisions.csv`](fomc_phrases/data/manual/stance_revisions.csv)).

The main design keeps the codes as first committed. Dropping them, or using the revised one, gives
no interval above zero for the full sample
([designs (a) and (d)](docs/results.md#variations-added-after-the-results-were-seen)).

## Known problems

1. The source of the statement text stores some characters wrongly, so 56 dates differ in length
   from the original cleaning audit. The saved phrase measures and controls therefore describe
   slightly different text from the one TF-IDF reads. `stage_fomc_inputs.py --repair-encoding`
   recovers the original exactly. The design audit uses the repaired text; the main results were
   not rerun on it.
2. Some choices use the whole sample. The cleaning rules and guidance patterns were written in
   hindsight. The lemmatiser behind the phrase measures checks words against the full vocabulary
   (design (b) removes this). TF-IDF and its SVD are fitted on each training window before that
   window is split for cross-validation.
3. These faults pull in both directions. Lookahead in the text measures favours the text. Hindsight
   in the controls favours the decision-only forecast. Design (b) removes the vocabulary lookahead
   and design (a) removes the stance and guidance controls. Neither gives an interval above zero.
4. USMPD timestamps are assumed to be the statement release times. This was not verified.
5. The intervals take the fitted forecasts as given and use blocks of 8 meetings. The Clark–West
   p-values in `summary.csv` use an iid standard error and are not the ones quoted above.

Two checks have not been run: ΔR² without the five meetings with the largest benchmark errors
(December 2008 alone is 10% of the benchmark's squared error), and a rate-change control taken from
the target-rate series and not from the statement.

## Press conferences

[Three further tests](reports/press-conference-tests/README.md) ask whether futures prices move with
the Chair's words, minute by minute. The rules, scores and code are here. The results are withheld
until the price data provider permits publication.

## Run it

Python 3.12, CPU only, about 2.5 minutes. This rebuilds the TF-IDF and phrase results and the
variations. The [full instructions](docs/reproduce.md) cover ChronoBERT, LDA and the tests.

```bash
python -m pip install -r requirements-fomc-baseline.txt
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_fomc_baseline.py
```

## Data, licences and attribution

No raw source file is committed. The repository holds derived values and short text fragments only.

| Source | What is in this repo | Terms |
|---|---|---|
| FOMC statements, Federal Reserve Board | phrase n-grams, removed boilerplate lines, per-statement measures | Board website: "information on Board's website is in the public domain and may be copied and distributed without permission. Please cite to the Board as the source." |
| `vtasca/fed-statement-scraping` (post-2000 statement text, pinned commit) | nothing; downloaded at run time to the git-ignored `data/` | the repository states no licence; the text it holds is Board public-domain text |
| FOMC press conference transcripts and recordings, Federal Reserve Board | nothing; downloaded at run time to the git-ignored `data/` | as for the statements |
| World Central Banks and Trillion Dollar Words, labelled sentences | scores for the Chair's sentences from models trained on them; no labelled sentence | CC BY-NC-SA 4.0 and CC BY-NC 4.0 |
| CME futures quotes, Databento | nothing | internal use only |
| Bluebooks and Tealbooks, Federal Reserve Board (draft statements) | URLs and SHA-256 in `draft_sources.csv` | as for the statements |
| FRASER, Federal Reserve Bank of St. Louis (1994–1999 statements) | URLs, sizes and SHA-256 in `download_log.csv`; fragments as above | free for non-commercial use with attribution. Source: FRASER, Federal Reserve Bank of St. Louis |
| USMPD, Federal Reserve Bank of San Francisco | point-in-time GSS `target`/`path` factors per event (derived; no raw futures quotes) | reproduction allowed if not for private gain and credited to the FRBSF. Source: Acosta, Ajello, Bauer, Loria & Miranda-Agrippino (2025), FRBSF Working Paper 2025-30 |

The code is under the [MIT licence](LICENSE). Data and text keep their sources' terms, above.

## Repository

| Path | Contents |
|---|---|
| `src/pit_text/` | point-in-time harness: as-of store, expanding-window ridge, TF-IDF/LDA/ChronoBERT featurisers, leakage probes. Manual: [docs/harness.md](docs/harness.md) |
| `fomc_phrases/` | phrase novelty and revival measures and decision controls for FOMC statements ([README](fomc_phrases/README.md)) |
| `scripts/` | FOMC staging, baseline runner, design audit, press-conference timings and tests, stance check |
| `reports/full-design/` | the primary design, all six measures |
| `reports/fomc-baseline-replacement/` | TF-IDF and phrase measures, primary and post-hoc designs |
| `reports/design-audit/` | what the measures can read, power, and later windows (post hoc) |
| `reports/stance-check/` | whether two language models can tell hawkish drafts from dovish ones: better than chance, below the bar |
| `reports/press-conference-tests/` | press-conference tests: rules, scores and checks; results withheld |
| `docs/note.md` | research note |
| `docs/results.md` | sample, settings, all tables and variations |
| `docs/reproduce.md` | commands, run times and tests |
| `docs/references.md` | papers behind the models, data and methods |
| `docs/forward-test.md` | the active forward test on 2027–2028 meetings |
| `config_fomc.yaml` | the design (see [Timeline](#timeline)) |
