"""Matching press-conference transcripts to recordings. All text here is synthetic."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_press_conferences as bpc  # noqa: E402

TRANSCRIPT = """June 1, 2030           Chair Example’s Press Conference            FINAL

                 Transcript of Chair Example’s Press Conference

       CHAIRMAN EXAMPLE: Good afternoon to you all. Rates in the U.S. rose toward our longer-
run goal of 1.1 percent. 1 The path for low-
and middle-income families is—
and stays—

1
    Chairman Example intended to say “paths.”
                                 1 of 2
\fJune 1, 2030           Chair Example’s Press Conference            FINAL

unchanged from . . . our last meeting.

       MICHELLE SMTH. Thank you. Ana.

   ANA McHONORÉ. Will rates rise again next year?

       CHAIR EXAMPLE We will decide that meeting by meeting.
                                 Page 2 of 2
"""
SPOKEN = [
    (100, "Good afternoon to you all."),
    (105, "Rates in the U.S. rose toward our longer-run goal of 1.1 percent."),
    (110, "The path for low- and middle-income families is—and stays—unchanged from . . . our last meeting."),
    (117, "Thank you."),
    (118, "Ana."),
    (119, "Will rates rise again next year?"),
    (125, "We will decide that meeting by meeting."),
]


def heard(spoken=SPOKEN, shift=0):
    return [(bpc.norm(w), shift + t + 0.4 * k) for t, text in spoken for k, w in enumerate(text.split()) if bpc.norm(w)]


def test_transcript_layout_becomes_labelled_sentences():
    rows, _ = bpc.build("20300601", TRANSCRIPT, heard())
    assert [r["text"] for r in rows] == [text for _, text in SPOKEN]
    assert [r["role"] for r in rows] == ["chair"] * 3 + ["staff"] * 2 + ["reporter", "chair"]
    assert [r["section"] for r in rows] == ["opening"] * 3 + ["questions"] * 4


def test_times_count_from_the_chairs_first_word_wherever_the_recording_starts():
    rows, coverage = bpc.build("20300601", TRANSCRIPT, heard())
    assert [r["start_s"] for r in rows] == pytest.approx([t - 100 for t, _ in SPOKEN], abs=0.5)
    assert coverage["used"]
    assert bpc.build("20300601", TRANSCRIPT, heard(shift=250))[0] == rows


def test_unmatched_words_are_interpolated_and_extrapolated():
    times, matched = bpc.align("er one two three um four five six er".split(),
                               [(w, t) for t, w in enumerate("one two three - four five six".split(), 1)])
    assert times == pytest.approx(range(9))
    assert matched == [False] + [True] * 3 + [False] + [True] * 3 + [False]


def test_words_heard_in_the_silence_before_the_speech_do_not_set_the_zero():
    words = [f"word{k}" for k in range(40)]
    speech = [(w, 60 + 0.4 * k) for k, w in enumerate(words)]
    assert bpc.align(words, [("word0", 5), *speech[1:]])[0] == pytest.approx([t for _, t in speech])


@pytest.mark.parametrize("greeting", [[], SPOKEN[:1]])
def test_another_conferences_recording_is_not_used(greeting):
    other = heard(greeting) + [(f"other{k}", 105 + k) for k in range(60)]
    assert not bpc.build("20300601", TRANSCRIPT, other)[1]["used"]


def test_transcript_that_does_not_open_with_the_chair_is_refused():
    with pytest.raises(ValueError, match="open with the Chair"):
        bpc.build("20300601", TRANSCRIPT.replace("CHAIRMAN EXAMPLE:", "Chairman Example"), heard())
