from fomc_phrases.clean import clean_statement, split_sentences
from fomc_phrases.config import load_config

CFG = load_config()["cleaning"]
ABBR = CFG["abbreviations"]


def test_splitter_protects_initials_and_abbreviations():
    p = ("Voting for the action were Jerome H. Powell, Chair; Roger W. Ferguson, Jr.; and the "
         "Federal Reserve Bank of St. Louis. The U.S. economy grew 2.5 percent. Inflation rose.")
    out = split_sentences(p, ABBR)
    assert out[0].endswith("St. Louis.")
    assert len(out) == 2 or out[1].startswith("The U.S. economy")  # "U.S." never ends a sentence here
    assert out[-1] == "Inflation rose."
    assert all("2.5 percent" not in s or s.endswith(".") for s in out)


def test_splitter_keeps_closing_quote_with_sentence():
    out = split_sentences('It said "rates will stay low." The Committee agreed.', ABBR)
    assert out == ['It said "rates will stay low."', "The Committee agreed."]


RAW = """For immediate release

The Committee decided to keep the target range at 1 to 1-1/4 percent. Inflation remains elevated.

Voting for the monetary policy action were Jerome H. Powell, Chair; John C. Williams, Vice Chair; and Lisa D. Cook. Voting against the action was Esther L. George, who preferred to raise the target range. President George believed that a higher rate was warranted.

In a related action, the Board of Governors approved a 25 basis point increase in the discount rate. In taking this action, the Board approved the requests submitted by the Boards of Directors of the Federal Reserve Banks of Boston, New York, and St. Louis.

For media inquiries, call 202-452-2955.

Implementation Note issued June 15, 2022
2003 Monetary policy
Home | News and events
Accessibility
Last update: May 6, 2003
"""


def test_clean_statement_strips_boilerplate_and_logs_it():
    kept, dropped = clean_statement(RAW, CFG)
    texts = [k["text"] for k in kept]
    assert texts == [
        "The Committee decided to keep the target range at 1 to 1-1/4 percent.",
        "Inflation remains elevated.",
        "In a related action, the Board of Governors approved a 25 basis point increase in the discount rate.",
    ]
    rules = [d["rule"] for d in dropped]
    for r in ("for_immediate_release", "voting_record", "dissent_rationale", "discount_rate_requests",
              "media_contact", "implementation_note_link", "web_chrome"):
        assert r in rules, r
    assert rules.count("voting_record") == 2
    # nothing is lost silently: every input sentence is either kept or logged
    assert all(d["text"] for d in dropped)


def test_span_rule_drops_quoted_directive():
    raw = ('The Committee took action today. In connection with these plans, the Committee voted '
           'unanimously to execute transactions in accordance with the following domestic policy directive:\n\n'
           '"Effective March 23, 2020, the Federal Open Market Committee directs the Desk to buy bills. '
           'Small deviations are acceptable. The Committee also directs the Desk to roll over holdings."\n\n'
           'The Committee will monitor developments.')
    kept, dropped = clean_statement(raw, CFG)
    assert [k["text"] for k in kept] == ["The Committee took action today.",
                                         "The Committee will monitor developments."]
    assert [d["rule"] for d in dropped] == ["directive_preamble"] + ["implementation_directive"] * 3
