# Forward test

The design in this repository was committed after a first full run (see the README
timeline). The forward test gives it a clean out-of-sample evaluation on meetings that
had not taken place when it was frozen.

**Frozen.** The tag `forward-test-2027` fixes `config_fomc.yaml` (SHA-256
`f2a6a94294b66c9f041e741b2a63371d3e376fab145074a10e80ba8f4b85d262`), the model code
under `src/` and `fomc_phrases/`, the stance codes and the guidance patterns.

**Events.** Every scheduled FOMC meeting from 1 January 2027 to 31 December 2028.

**Procedure.**
1. Statement text is taken from the Federal Reserve Board's press release.
2. The path surprise is computed with the frozen `pit_text.ingest.gss` code from the
   first USMPD release that contains the meeting. Earlier events keep their committed
   values.
3. Guidance patterns and stance codes are not edited. A statement that matches no
   pattern is coded as no guidance change.
4. Each model is refit with all events available before the meeting, exactly as in
   the historical run, and scored once.

**Primary outcome.** ΔR² for the signed path surprise for each of the six configured
measures (ChronoBERT, TF-IDF, LDA, revival, novelty, and the contaminated benchmark),
pooled over all forward events, with the same block bootstrap.

**Changes.** Any code needed to collect new inputs is added in separate commits. The
diff of `src/`, `fomc_phrases/` and `config_fomc.yaml` against the tag will be
reported with the result. Any change to them is reported as a deviation.
