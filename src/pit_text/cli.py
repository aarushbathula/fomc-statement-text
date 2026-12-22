"""Command line: ``pit-text <command>``. Run from the repo root (paths are relative)."""
from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import List, Optional

import pandas as pd
import typer

from .analysis.first_test import RegressionSpec, run_first_test
from .analysis.inference import gain_inference
from .asof import Store
from .baselines.lda import LdaFeaturizer
from .baselines.table import TableFeaturizer
from .baselines.tfidf import TfidfFeaturizer
from .baselines.unconstrained import CONTAMINATED_NAME, unconstrained_featurizer
from .chunking import ChunkConfig
from .config import Config, FirstTestCfg, load_config
from .embed import EmbeddingCache, EmbeddingFeaturizer, embed_documents, get_encoder
from .ingest.fomc import load_fomc
from .ingest.gss import full_sample_gss, load_usmpd_statements, pit_gss
from .ingest.documents import ingest_raw, load_documents, save_documents
from .ingest.surprises import decision_feature_names, load_surprises, require_decision_columns
from .vintages import get_registry

app = typer.Typer(add_completion=False, help=__doc__)
log = logging.getLogger("pit_text")

SYNTHETIC_BANNER = "*** SYNTHETIC SMOKE-TEST DATA: plumbing check only, numbers mean nothing ***"


def _setup(config: Path) -> Config:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("gensim", "httpx", "urllib3", "smart_open"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    return load_config(config)


def _registry(cfg: Config, refresh: bool = False):
    v = cfg.vintages
    return get_registry(v.org, v.pattern, v.confirmed, cfg.paths.registry_cache, refresh)


def _ingest(cfg: Config, synthetic: bool) -> Path:
    docs = ingest_raw(cfg.paths.raw, cfg.ingest.release_defaults, cfg.timezone, synthetic)
    out = cfg.paths.processed / ("SYNTHETIC_documents.parquet" if synthetic else "documents.parquet")
    save_documents(docs, out)
    log.info("ingested %d documents -> %s", len(docs), out)
    return out


def _first_test(cfg: Config, documents: Path, ft: Optional[FirstTestCfg] = None, suffix: str = "") -> pd.DataFrame:
    docs = load_documents(documents)
    ft = ft or cfg.first_test
    # The CSV serves every configured test, so text columns any of them declares must parse.
    categoricals = {k: v for t in (cfg.first_test, *cfg.secondary_tests) for k, v in t.decision_categoricals.items()}
    surprises = load_surprises(cfg.paths.surprises, cfg.label_lag, cfg.timezone, categoricals)
    decision = decision_feature_names(ft.decision_columns, ft.decision_categoricals)
    require_decision_columns(surprises, decision)
    store = Store(
        docs,
        surprises,
        target_column=ft.target,
        decision_columns=decision,
        input_doc_types=cfg.events.input_doc_types,
        input_tolerance=cfg.input_tolerance,
        local_tz=cfg.timezone,
    )
    registry = _registry(cfg)
    cache = EmbeddingCache(cfg.paths.processed / "embeddings")
    chunk_cfg = ChunkConfig(cfg.chunking.window, cfg.chunking.stride)
    encoder_factory = partial(get_encoder, device=cfg.device, batch_size=cfg.embedding.batch_size)

    def embedder(ds, vintage):
        return embed_documents(ds, vintage, cache, chunk_cfg, cfg.embedding.pooling, encoder_factory)

    inputs = cfg.events.input_doc_types
    featurizers = [
        EmbeddingFeaturizer(
            "chrono",
            lambda asof: asof.select_vintage(registry, override=cfg.vintages.override),
            embedder, cfg.embedding.pca_components, inputs,
        ),
        TfidfFeaturizer(cfg.tfidf.max_features, cfg.tfidf.min_df, cfg.tfidf.svd_components, cfg.tfidf.refit),
        LdaFeaturizer(cfg.lda.num_topics, cfg.lda.passes, cfg.lda.no_below, cfg.lda.no_above,
                      cfg.lda.seed, cfg.lda.refit),
    ]
    if cfg.phrases is not None:
        featurizers += [TableFeaturizer.from_csv(name, cfg.phrases.table, cols)
                        for name, cols in cfg.phrases.measures.items()]
    if cfg.unconstrained.enabled:
        featurizers.append(
            unconstrained_featurizer(cfg.unconstrained.model, embedder, cfg.embedding.pca_components, inputs)
        )
    else:
        log.warning("unconstrained (contaminated) benchmark disabled in this run")
    spec = RegressionSpec(tuple(decision), tuple(cfg.expanding.alphas), cfg.expanding.cv_splits,
                          cfg.expanding.min_train, ft.orthogonality_warn_below)
    table, preds = run_first_test(store, featurizers, spec)

    prefix = "SYNTHETIC_" if store.synthetic else ""
    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.paths.processed / f"{prefix}first_test{suffix}.csv", index=False)
    preds.to_parquet(cfg.paths.processed / f"{prefix}first_test{suffix}_predictions.parquet", index=False)
    if store.synthetic:
        typer.echo(SYNTHETIC_BANNER)
    typer.echo(table.to_string(index=False, float_format=lambda x: f"{x: .3f}"))
    if CONTAMINATED_NAME in set(preds["measure"]):
        by = {k: g for k, g in preds.groupby("measure")}
        c = gain_inference(by["chrono"], by[CONTAMINATED_NAME])
        typer.echo(f"contaminated minus chrono, R2: {c['gain']:.3f} [{c['gain_lo']:.3f}, {c['gain_hi']:.3f}] "
                   "(non-nested: ignore Clark-West)")
    typer.echo(f"\nwritten to {cfg.paths.processed / f'{prefix}first_test{suffix}.csv'}")
    return table


@app.command("refresh-vintages")
def refresh_vintages(config: Path = Path("config_fomc.yaml")):
    """Query the Hugging Face Hub for ChronoBERT checkpoints and cache the registry."""
    cfg = _setup(config)
    for v in _registry(cfg, refresh=True):
        typer.echo(f"{v.cutoff}  {v.repo_id}")


@app.command()
def ingest(config: Path = Path("config_fomc.yaml")):
    """Parse the files in data/raw into data/processed/documents.parquet."""
    _ingest(_setup(config), synthetic=False)


@app.command("fomc-gss")
def fomc_gss(
    usmpd: Path = Path("data/surprises/frbsf_usmpd/USMPD.xlsx"),
    out_dir: Path = Path("data/surprises"),
    min_train: int = 40,
):
    """Point-in-time GSS target/path factors for FOMC statements from USMPD.

    Writes fomc_gss_pit.csv (each event fit on earlier events only) and
    fomc_gss_fullsample_CONTAMINATED.csv (gss.R's full-sample fit, comparison only)."""
    events = load_usmpd_statements(usmpd)
    pit = pit_gss(events, min_train=min_train)
    full = full_sample_gss(events)
    out_dir.mkdir(parents=True, exist_ok=True)
    pit.to_csv(out_dir / "fomc_gss_pit.csv", index=False)
    full.to_csv(out_dir / "fomc_gss_fullsample_CONTAMINATED.csv", index=False)
    typer.echo(f"{len(pit)} point-in-time events ({pit['event_datetime'].min()} to {pit['event_datetime'].max()}), "
               f"{len(events) - len(pit)} dropped for < {min_train} earlier events")


@app.command("fomc-ingest")
def fomc_ingest(root: Path = Path("fomc_phrases"), config: Path = Path("config_fomc.yaml")):
    """Build the FOMC documents, surprise CSV and phrase table from fomc_phrases' outputs."""
    cfg = _setup(config)
    if cfg.phrases is None:
        raise typer.BadParameter("config has no `phrases` section")
    docs, surprises, phrases = load_fomc(root)
    save_documents(docs, cfg.paths.processed / "documents.parquet")
    for df, path in ((surprises, cfg.paths.surprises), (phrases, cfg.phrases.table)):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    typer.echo(f"{len(docs)} statements, {docs[0].period} to {docs[-1].period} -> {cfg.paths.processed}")


@app.command("first-test")
def first_test(config: Path = Path("config_fomc.yaml")):
    """Expanding-window test: does text explain path surprises beyond the decision?"""
    cfg = _setup(config)
    documents = cfg.paths.processed / "documents.parquet"
    _first_test(cfg, documents)
    for ft in cfg.secondary_tests:
        _first_test(cfg, documents, ft, f"_{ft.target}")


@app.command()
def probes(
    vintage: Optional[List[str]] = typer.Option(None, help="repo id(s); repeatable"),
    all_vintages: bool = typer.Option(False, "--all", help="every checkpoint (~600 MB download each)"),
    mode: str = typer.Option("l2r", help="l2r (chain rule) or single (plain pseudo-log-likelihood)"),
    config: Path = Path("config_fomc.yaml"),
):
    """Contrastive leakage probes: vintage x probe matrix of P(true | candidates)."""
    from .leakage.probes import (
        HFContrastiveScorer,
        controls_summary,
        load_probes,
        matrix,
        run_probes,
        signature,
    )

    cfg = _setup(config)
    registry = _registry(cfg)
    chosen = registry if all_vintages else [v for v in registry if v.repo_id in (vintage or [cfg.vintages.confirmed])]
    if not chosen:
        raise typer.BadParameter("no matching vintage in the registry")
    out = cfg.paths.processed
    out.mkdir(parents=True, exist_ok=True)
    suffix = ("" if mode == "l2r" else f"_{mode}") + ("" if all_vintages else "_selected")

    def checkpoint(partial_results: pd.DataFrame) -> None:  # keep progress if a download fails midway
        partial_results.to_csv(out / f"leakage_probes{suffix}.csv", index=False)
        log.info("probed %s", partial_results["vintage"].iloc[-1])

    results = run_probes(chosen, load_probes(cfg.paths.probes),
                         partial(HFContrastiveScorer, device=cfg.device, mode=mode), on_vintage=checkpoint)
    grid = matrix(results)
    grid.to_csv(out / f"leakage_probes_matrix{suffix}.csv")
    matrix(results, "p_true").to_csv(out / f"leakage_probes_matrix_raw{suffix}.csv")
    signature(results).to_csv(out / f"leakage_probes_signature{suffix}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        typer.echo("Prior-adjusted P(true | candidates); rows = probes, columns = vintage cutoff year")
        typer.echo(grid.T.rename(columns=lambda c: f"{c.year % 100:02d}").round(2).to_string())
        typer.echo("\nPer probe, vintages before vs after the fact (prior-adjusted):")
        typer.echo(signature(results).round(3).to_string(index=False))
        typer.echo("\nControls per vintage (prior-adjusted | raw):")
        both = controls_summary(results).merge(controls_summary(results, "p_true"), on=["cutoff", "n_controls"],
                                               suffixes=("", "_raw"))
        typer.echo(both.round(3).to_string(index=False))
        flagged = results[results.flag]
        if len(flagged):
            typer.echo("\nFLAGGED (fact dated after cutoff, prior-adjusted P(true) >= 0.5):")
            cols = ["cutoff", "probe", "fact_date", "p_true_adj", "p_true", "chance"]
            typer.echo(flagged[cols].round(3).to_string(index=False))
    typer.echo(f"\nwritten to {out}/leakage_probes*{suffix}.csv")


@app.command()
def smoke(
    with_unconstrained: bool = typer.Option(
        False, "--with-unconstrained", help="also run the CONTAMINATED benchmark (downloads its encoder, ~600 MB)"
    ),
    config: Path = Path("config_fomc.yaml"),
):
    """End-to-end run on SYNTHETIC data with the 1999 checkpoint only."""
    from .synthetic import generate

    cfg = _setup(config).for_smoke()
    if with_unconstrained:
        cfg = cfg.model_copy(update={"unconstrained": cfg.unconstrained.model_copy(update={"enabled": True})})
    typer.echo(SYNTHETIC_BANNER)
    generate(cfg.smoke.data_dir, tz=cfg.timezone)
    documents = _ingest(cfg, synthetic=True)
    table = _first_test(cfg, documents)
    if table.empty or table["n_oos"].min() == 0 or table["r2_decision_plus_text"].isna().any():
        raise typer.Exit(code=1)
    typer.echo("smoke OK")


if __name__ == "__main__":
    app()
