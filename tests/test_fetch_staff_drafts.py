"""Struck-out words are dropped, underlined ones kept, and a draft ends where its page does."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_staff_drafts as drafts  # noqa: E402

WORD = {"x0": 100, "x1": 140, "top": 200, "bottom": 212}


def test_struck_is_not_underlined():
    assert drafts.struck(WORD, [(98, 142, 206)])
    assert not drafts.struck(WORD, [(98, 142, 212)])
    assert not drafts.struck(WORD, [(98, 110, 206)])


def page(*lines):
    return [(x, x) for x in lines]


def test_a_draft_ends_at_the_page_unless_it_continues():
    body = "1. Information received since the last meeting shows moderate growth. " * 5
    got = drafts.statements([
        page("JUNE 2016 ALTERNATIVE A", body, "2. The Committee seeks price", "Page 24 of 54"),
        page("Class I FOMC - Restricted Controlled (FR)", "stability at ¼ to ½ percent."),
        page("3. The Committee will act as needed."),
        page("The arguments for this draft are as follows."),
        page("ALTERNATIVE C FOR JUNE 2016", body), page("THE CASE FOR ALTERNATIVE C", "Not a draft.")])
    assert got["A"].endswith("The Committee seeks price stability at 1/4 to 1/2 percent. The Committee will act as needed.")
    assert "Not a draft" not in got["C"] and set(got) == {"A", "C"}


def test_the_implementation_note_is_not_a_draft():
    body = "Information received since the last meeting shows moderate growth. " * 5
    got = drafts.statements([page("PRELIMINARY DRAFT OF ALTERNATIVE A FOR JULY 2019", body),
                         page("ALTERNATIVE A FOR JULY 2019", "Release Date: July 31, 2019", "Decisions of the Desk. " * 20)])
    assert got == {"A": body.strip()}


def test_tidy():
    assert drafts.tidy("rate at 2 to 2¼ percent [generally] , s and a rise") == "rate at 2 to 2-1/4 percent generally, and a rise"
    assert drafts.tidy("2. It will act. 6. ") == "It will act."


def test_pair_takes_the_tightest_draft_and_skips_a_blank_first_paragraph():
    rest = "Consistent with its statutory mandate, the Committee seeks price stability."
    assert drafts.pair({"A": "easy", "C": "tight", "D": "tightest"}) == ("easy", "tightest")
    assert drafts.pair({"A": "Information since the Committee met in ... " + rest, "C": "Growth. " + rest}) == (rest, rest)
    assert drafts.pair({"A": "easy", "B": "middle"}) is None


def test_a_note_about_the_directive_ends_the_draft():
    body = "Information received since the last meeting shows moderate growth. " * 5
    got = drafts.statements([page("ALTERNATIVE A FOR JANUARY 2016 FOMC", body),
                             page("ALTERNATIVE C", body, "The directive for Alternative C appears later in this section.")])
    assert got == {"A": body.strip(), "C": body.strip()}
