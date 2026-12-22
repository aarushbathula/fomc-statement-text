"""Unit checks for source verification and reproducible statement cleaning."""
import importlib.util
from pathlib import Path

import pytest
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stage_fomc_inputs.py"
spec = importlib.util.spec_from_file_location("fomc_staging", SCRIPT)
staging = importlib.util.module_from_spec(spec)
spec.loader.exec_module(staging)


def test_fetch_requires_correct_checksum_and_preserves_cache(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("public source", encoding="utf-8")
    dest = tmp_path / "cache" / "source.txt"
    expected = staging.sha256(source)
    assert staging.fetch_checked(source.as_uri(), dest, expected).read_bytes() == source.read_bytes()
    source.write_text("changed source", encoding="utf-8")
    assert staging.fetch_checked(source.as_uri(), dest, expected).read_text() == "public source"
    dest.write_text("corrupted cache", encoding="utf-8")
    with pytest.raises(ValueError, match="cached checksum mismatch"):
        staging.fetch_checked(source.as_uri(), dest, expected)
    assert dest.read_text() == "corrupted cache"


def test_fetch_rejects_modified_download_before_writing(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("changed", encoding="utf-8")
    destination = tmp_path / "dest.txt"
    with pytest.raises(ValueError, match="checksum mismatch"):
        staging.fetch_checked(source.as_uri(), destination, "0" * 64)
    assert not destination.exists()


def test_clean_rows_matches_cleaner_and_logs_removals():
    config_path = staging.PHRASES / "config.yaml"
    cleaning = yaml.safe_load(config_path.read_text())["cleaning"]
    raw = "For immediate release\n\nThe Committee decided to maintain its target."
    sentences, drops, summary = staging.clean_rows([{"date": "2001-01-01", "raw_text": raw}], cleaning)
    assert sentences["text"].tolist() == ["The Committee decided to maintain its target."]
    assert drops["rule"].tolist() == ["for_immediate_release"]
    assert summary.loc[0, "n_sentences_kept"] == 1
    assert summary.loc[0, "n_pieces_stripped"] == 1


def test_repair_encoding_only_touches_the_fault():
    broken = "Committee’s".encode().decode("latin-1")
    assert staging.repair_encoding(broken) == "Committee’s"
    for clean in ("5-1/4 percent", "Committee’s", "café"):
        assert staging.repair_encoding(clean) == clean
