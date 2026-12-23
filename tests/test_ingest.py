from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from pit_text.asof import Store
from pit_text.config import load_config
from pit_text.ingest.documents import ingest_raw, load_documents, save_documents
from pit_text.ingest.surprises import decision_feature_names, load_surprises, require_decision_columns
from pit_text.synthetic import MARKER, generate

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config_fomc.yaml")


DECISION = decision_feature_names(CFG.first_test.decision_columns, CFG.first_test.decision_categoricals)


def test_default_decision_is_rate_change_and_stance_not_the_target_surprise():
    assert DECISION == ["rate_change_bps", "stance_change=tighter", "stance_change=looser", "stance_change=ambiguous"]
    assert "target" not in DECISION


def test_categorical_decision_columns_use_fixed_levels(tmp_path):
    p = tmp_path / "s.csv"
    levels = {"stance_change": ["none", "tighter", "looser", "ambiguous"]}
    p.write_text("event_datetime,target,path,rate_change_bps,stance_change\n"
                 "2019-02-07 10:00,1.5,-2.0,-25,looser\n2019-04-04 10:00,0,1,0,none\n")
    a, b = load_surprises(p, timedelta(hours=24), categoricals=levels)
    assert a.extras == {"rate_change_bps": -25.0, "stance_change=tighter": 0.0, "stance_change=looser": 1.0,
                        "stance_change=ambiguous": 0.0}
    assert b.extras == {"rate_change_bps": 0.0, "stance_change=tighter": 0.0, "stance_change=looser": 0.0,
                        "stance_change=ambiguous": 0.0}
    require_decision_columns([a, b], DECISION)
    # a level the researcher did not declare is an error, never a new data-driven column
    p.write_text("event_datetime,target,path,stance_change\n2019-02-07 10:00,1,1,hawkish\n")
    with pytest.raises(ValueError, match="hawkish"):
        load_surprises(p, timedelta(hours=24), categoricals=levels)
    # undeclared text column, and a CSV without the configured regressors, both fail with the fix
    with pytest.raises(ValueError, match="decision_categoricals"):
        load_surprises(p, timedelta(hours=24))
    p.write_text("event_datetime,target,path\n2019-02-07 10:00,1,1\n")
    with pytest.raises(ValueError, match="stance_change"):
        load_surprises(p, timedelta(hours=24), categoricals=levels)
    with pytest.raises(ValueError, match="rate_change_bps"):
        require_decision_columns(load_surprises(p, timedelta(hours=24)), DECISION)


@pytest.mark.parametrize("row", ["2019-02-07 10:00,,1", "2019-02-07 10:00,1,", "2019-02-07 10:00,inf,1"])
def test_blank_or_infinite_target_or_path_is_rejected(tmp_path, row):
    p = tmp_path / "s.csv"
    p.write_text(f"event_datetime,target,path\n{row}\n")
    with pytest.raises(ValueError, match="finite"):
        load_surprises(p, timedelta(hours=24))


def write(d, name, text="Policy rate unchanged."):
    (d / name).write_text(text)


def test_config_loads_and_smoke_overrides():
    smoke = CFG.for_smoke()
    assert CFG.chunking.window == 1024 and CFG.vintages.override is None
    assert smoke.vintages.override == "manelalab/chrono-bert-v1-19991231"
    assert "smoke" in str(smoke.paths.raw) and "SYNTHETIC" in smoke.paths.surprises.name


def test_statement_and_minutes_release_times(tmp_path):
    write(tmp_path, "2019-02-07_statement.txt")
    write(tmp_path, "2019-02-07_minutes.txt")
    write(tmp_path, "2019-02-07_other_press.html", "<html><script>x()</script><p>Stance neutral.</p></html>")
    write(tmp_path, "notes.txt")  # ignored: no date/doc_type
    docs = {d.doc_type: d for d in ingest_raw(tmp_path, CFG.ingest.release_defaults)}
    assert set(docs) == {"statement", "minutes", "other"}
    assert docs["statement"].available_at == datetime(2019, 2, 7, 15, 0, tzinfo=timezone.utc)  # 10:00 Eastern
    # minutes: same meeting (period) but public 14 days later at 17:00 Eastern
    assert docs["minutes"].period == date(2019, 2, 7)
    assert docs["minutes"].available_at == datetime(2019, 2, 21, 22, 0, tzinfo=timezone.utc)
    assert docs["other"].text == "Stance neutral."


def test_manifest_overrides_available_at(tmp_path):
    write(tmp_path, "2019-02-07_statement.txt")
    (tmp_path / "manifest.csv").write_text("filename,available_at\n2019-02-07_statement.txt,2019-02-07T11:45:00\n")
    (doc,) = ingest_raw(tmp_path, CFG.ingest.release_defaults)
    assert doc.available_at == datetime(2019, 2, 7, 16, 45, tzinfo=timezone.utc)  # naive manifest time = Eastern


def test_synthetic_prefix_must_match_flag(tmp_path):
    write(tmp_path, "SYNTHETIC_2019-02-07_statement.txt")
    with pytest.raises(ValueError, match="SYNTHETIC"):
        ingest_raw(tmp_path, CFG.ingest.release_defaults, synthetic=False)
    assert ingest_raw(tmp_path, CFG.ingest.release_defaults, synthetic=True)[0].synthetic


def test_surprise_csv_validation(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("event_datetime,target,path,rate_change_bps\n2019-02-07 10:00,1.5,-2.0,-25\n2019-04-04T10:00:00-04:00,0,1,0\n")
    a, b = load_surprises(p, timedelta(hours=24))
    assert a.event_datetime == datetime(2019, 2, 7, 15, 0, tzinfo=timezone.utc)  # naive = Eastern
    assert a.available_at - a.event_datetime == timedelta(hours=24)
    assert a.event_id == "2019-02-07T1000" and a.extras == {"rate_change_bps": -25.0}
    assert b.event_datetime == datetime(2019, 4, 4, 14, 0, tzinfo=timezone.utc)
    p.write_text("event_datetime,target\n2019-02-07 10:00,1.5\n")
    with pytest.raises(ValueError, match="path"):
        load_surprises(p, timedelta(hours=24))
    p.write_text("event_datetime,target,path\n2019-02-07 10:00,abc,1\n")
    with pytest.raises(ValueError):
        load_surprises(p, timedelta(hours=24))


def test_synthetic_data_is_marked_everywhere_and_roundtrips(tmp_path):
    generate(tmp_path)
    files = sorted((tmp_path / "raw").iterdir())
    assert len(files) == 64 and all(f.name.startswith("SYNTHETIC_") for f in files)
    assert all(f.read_text().startswith(MARKER) for f in files)
    docs = ingest_raw(tmp_path / "raw", CFG.ingest.release_defaults, synthetic=True)
    save_documents(docs, tmp_path / "docs.parquet")
    assert load_documents(tmp_path / "docs.parquet") == docs
    surs = load_surprises(tmp_path / "surprises" / "SYNTHETIC_surprises.csv", CFG.label_lag,
                          categoricals=CFG.first_test.decision_categoricals)
    require_decision_columns(surs, DECISION)
    assert len(surs) == 32 and all(s.synthetic for s in surs) and all(d.synthetic for d in docs)
    store = Store(docs, surs, decision_columns=DECISION)
    assert store.synthetic
    assert set(dict(store.event_inputs(store.schedule()[0]).decision)) == set(DECISION)
    # every event found its statement, and only its statement
    assert all([d.doc_type for d in store.event_inputs(e).docs] == ["statement"] for e in store.schedule())
