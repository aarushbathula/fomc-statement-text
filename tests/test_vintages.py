from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from conftest import ist
from pit_rbi.asof import LookaheadError
from pit_rbi.schemas import Vintage
from pit_rbi.vintages import (
    RegistryError,
    fetch_registry,
    load_registry,
    parse_cutoff,
    save_registry,
    select_vintage,
)

PATTERN = r"^manelalab/chrono-bert-v1-(\d{8})$"
CONFIRMED = "manelalab/chrono-bert-v1-19991231"
REG = [Vintage(repo_id=f"manelalab/chrono-bert-v1-{y}1231", cutoff=date(y, 12, 31)) for y in range(1999, 2025)]


def test_parse_cutoff():
    assert parse_cutoff(CONFIRMED, PATTERN) == date(1999, 12, 31)
    assert parse_cutoff("manelalab/chrono-gpt-v1-19991231", PATTERN) is None


def test_jan_1_event_gets_previous_year_not_same_year():
    v = select_vintage(ist(2018, 1, 1, 10), REG)
    assert v.cutoff == date(2017, 12, 31)  # never the 2018-12-31 checkpoint


def test_cutoff_equal_to_event_date_is_excluded():
    """Strict inequality: an event ON the cutoff day must use the year before."""
    v = select_vintage(datetime(2018, 12, 31, 12, tzinfo=timezone.utc), REG)
    assert v.cutoff == date(2017, 12, 31)
    v = select_vintage(datetime(2019, 1, 1, 0, 0, tzinfo=timezone.utc), REG)
    assert v.cutoff == date(2018, 12, 31)


def test_date_is_taken_in_utc_so_early_ist_jan_1_is_conservative():
    # 2019-01-01 02:00 IST is still 2018-12-31 in UTC -> cutoff 2018-12-31 not allowed
    v = select_vintage(ist(2019, 1, 1, 2), REG)
    assert v.cutoff == date(2017, 12, 31)


def test_every_selection_is_strictly_before():
    for y in range(2001, 2026):
        for m, d in [(1, 1), (6, 15), (12, 31)]:
            t = ist(y, m, d, 10)
            assert select_vintage(t, REG).cutoff < t.astimezone(timezone.utc).date()


def test_no_eligible_vintage_raises():
    with pytest.raises(LookaheadError):
        select_vintage(ist(1999, 6, 1), REG)


def test_override_is_still_checked():
    assert select_vintage(ist(2020, 2, 6), REG, override=CONFIRMED).repo_id == CONFIRMED
    with pytest.raises(LookaheadError):
        select_vintage(ist(2020, 2, 6), REG, override="manelalab/chrono-bert-v1-20201231")
    with pytest.raises(KeyError):
        select_vintage(ist(2020, 2, 6), REG, override="nope")


def test_fetch_registry_parses_and_ignores_other_families():
    names = [CONFIRMED, "manelalab/chrono-bert-v1-20001231", "manelalab/chrono-gpt-v1-19991231"]
    reg = fetch_registry("manelalab", PATTERN, CONFIRMED, list_repo_ids=lambda org: names)
    assert [v.cutoff for v in reg] == [date(1999, 12, 31), date(2000, 12, 31)]


def test_fetch_registry_stops_on_unexpected_naming():
    names = ["manelalab/chronobert-1999", "manelalab/chronobert-2000"]
    with pytest.raises(RegistryError, match="chronobert-1999"):
        fetch_registry("manelalab", PATTERN, CONFIRMED, list_repo_ids=lambda org: names)


def test_registry_cache_roundtrip(tmp_path):
    save_registry(REG, tmp_path / "r.json")
    assert load_registry(tmp_path / "r.json") == REG
