"""Audit of the design: can the text measures read a statement, and what can the test detect?

Post hoc. Uses the frozen featurisers in src/ and changes nothing there.

    python scripts/stage_fomc_inputs.py --no-fraser --repair-encoding --output data/fomc-repaired
    python scripts/design_audit.py [--usmpd USMPD.xlsx] [--embeddings DIR --registry vintage_registry.json]

Without --embeddings the ChronoBERT and ModernBERT rows are skipped; without --usmpd,
the press-conference rows. Definitions and results: reports/design-audit/README.md.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pit_text.analysis.inference import gain_inference  # noqa: E402
from pit_text.asof import Store  # noqa: E402
from pit_text.baselines.lda import LdaFeaturizer  # noqa: E402
from pit_text.baselines.table import TableFeaturizer  # noqa: E402
from pit_text.baselines.tfidf import TfidfFeaturizer  # noqa: E402
from pit_text.baselines.unconstrained import unconstrained_featurizer  # noqa: E402
from pit_text.config import load_config  # noqa: E402
from pit_text.ingest.documents import load_documents  # noqa: E402
from pit_text.ingest.surprises import decision_feature_names, load_surprises  # noqa: E402

INPUTS = ROOT / "data" / "fomc-repaired"
OUT = ROOT / "data" / "design-audit"  # git-ignored; the committed run used every optional input
T0 = 48  # expanding.min_train
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
SHARES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)


# ---------------------------------------------------------------- estimators

def ridge(X, Y, Xv, alphas=ALPHAS):
    """The frozen StandardScaler + Ridge, for many outcomes at once: (alpha, row, outcome)."""
    mean, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z, V, ym = (X - mean) / sd, (Xv - mean) / sd, Y.mean(0)
    w, Q = np.linalg.eigh(Z.T @ Z)
    B = Q.T @ (Z.T @ (Y - ym))
    return np.stack([V @ Q @ (B / (w + a)[:, None]) + ym for a in alphas])


def kernel_ridge(K, C, Y, Kv, Cv, alphas=ALPHAS):
    """Ridge on the text through its kernel; controls and intercept in C unpenalised."""
    out = []
    for a in alphas:
        V = K / a + np.eye(len(K))
        VC, VY = np.linalg.solve(V, C), np.linalg.solve(V, Y)
        b = np.linalg.lstsq(C.T @ VC, C.T @ VY, rcond=None)[0]
        out.append(Cv @ b + Kv / a @ (VY - VC @ b))
    return np.stack(out)


def tuned(fit, n, Y):
    """Penalty by the frozen rule: 3-fold time-series CV on the n past rows, one per outcome."""
    sse = 0
    for a, b in TimeSeriesSplit(3).split(np.zeros(n)):
        sse = sse + ((fit(a, b) - Y[b]) ** 2).sum(1)
    return sse.argmin(0)


def expanding(Y, controls=None, features=None, kernels=None, first=T0):
    """Out-of-sample forecasts from row ``first`` on. ``features[i]`` / ``kernels[i]`` hold rows
    0..i with everything fitted on rows before i. Kernels leave the controls unpenalised."""
    Y = Y.reshape(len(Y), -1).astype(float)
    pred = np.empty((len(Y) - first, Y.shape[1]))
    for j, i in enumerate(range(first, len(Y))):
        y, cols = Y[:i], np.arange(Y.shape[1])
        C = np.empty((i + 1, 0)) if controls is None else controls[: i + 1]
        if kernels is not None:
            K, C = kernels[i], np.column_stack([np.ones(i + 1), C])
            k = tuned(lambda a, b: kernel_ridge(K[np.ix_(a, a)], C[a], y[a], K[np.ix_(b, a)], C[b]), i, y)
            f = kernel_ridge(K[:i, :i], C[:i], y, K[i:, :i], C[i:])
        else:
            X = C if features is None else np.hstack([C, features[i]])
            k = tuned(lambda a, b: ridge(X[a], y[a], X[b]), i, y)
            f = ridge(X[:i], y, X[i:])
        pred[j] = f[k, 0, cols]
    return pred


def ols(Y, controls, first=T0):
    """Expanding least squares on the controls: the benchmark for the kernel measures."""
    Y, X = Y.reshape(len(Y), -1), np.column_stack([np.ones(len(Y)), controls])
    return np.stack([X[i] @ np.linalg.lstsq(X[:i], Y[:i], rcond=None)[0] for i in range(first, len(Y))])


def running_mean(Y, first=T0):
    Y = Y.reshape(len(Y), -1)
    return np.stack([Y[:i].mean(0) for i in range(first, len(Y))])


def clark_west(y, p0, p1):
    f = (y - p0) ** 2 - (y - p1) ** 2 + (p0 - p1) ** 2
    return f.mean(0) / (f.std(0, ddof=1) / np.sqrt(len(f)))


def compare(y, p0, p1, bench, n_boot=5000):
    """The repository's own gain and block-bootstrap interval."""
    frame = pd.DataFrame({"event_id": range(len(y)), "event_datetime": range(len(y)), "y_true": y, "y_bench": bench})
    g = gain_inference(frame.assign(y_pred=p0), frame.assign(y_pred=p1), n_boot=n_boot)
    return {"r2_base": 1 - ((y - p0) ** 2).sum() / ((y - bench) ** 2).sum(), **g}


# ---------------------------------------------------------------- text measures

def ngram_level(texts, i):
    """Every 1- and 2-gram, tf-idf weighted, vocabulary from texts before i."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(texts[:i])
    Z = vec.transform(texts[: i + 1]).toarray()
    return Z - Z[:i].mean(0)


def ngram_change(texts, i):
    """1- and 2-grams added (+1) and removed (-1) since the previous scheduled statement."""
    vec = CountVectorizer(ngram_range=(1, 2), min_df=2, binary=True).fit(texts[:i])
    d = np.diff(vec.transform(texts[: i + 1]).toarray().astype(float), axis=0, prepend=np.nan)
    d[0] = 0
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1)


def to_kernel(Z, i):
    K = Z @ Z.T
    return K / (np.trace(K[:i, :i]) / i)


def compressed(job):
    """One frozen featuriser, refit per window; rows 0..i in window i."""
    name, featurizer, store = job
    events = store.schedule()
    inputs = [store.event_inputs(e) for e in events]
    return name, {i: np.asarray(featurizer.fit(store.asof(events[i].event_datetime))
                                .at(events[i].event_datetime)(inputs[: i + 1]), float)
                  for i in range(T0, len(events))}


def kernels_for(job):
    name, build, arg, n = job
    return name, {i: to_kernel(build(arg, i), i) for i in range(T0, n)}


def bert_full(emb, i):
    """All 768 ChronoBERT dimensions from the checkpoint chosen for event i."""
    Z = emb[i]
    return (Z - Z[:i].mean(0)) / Z[:i].std(0)


# ---------------------------------------------------------------- experiments

def simulate(job):
    """Outcomes with the decision's fitted part, resampled residuals and a planted text signal
    worth ``share`` of the residual variance, pushed through the whole forecasting exercise."""
    name, share, sims, y, D, basis, features, kernels, seed = job
    rng = np.random.default_rng(seed)
    n, block = len(y), 8
    X = np.column_stack([np.ones(n), D])
    fitted = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - fitted
    signal = basis @ rng.standard_normal((basis.shape[1], sims))
    signal -= X @ np.linalg.lstsq(X, signal, rcond=None)[0]
    starts = rng.integers(0, n, (-(-n // block), sims))
    noise = res[((starts[:, None] + np.arange(block)[None, :, None]) % n).reshape(-1, sims)[:n]]
    Y = fitted[:, None] + res.std() * (np.sqrt(share) * signal / signal.std(0)
                                       + np.sqrt(1 - share) * noise / noise.std(0))
    p0 = expanding(Y, D) if kernels is None else ols(Y, D)
    p1 = expanding(Y, D, features, kernels)
    t, mean = Y[T0:], running_mean(Y)
    cw = clark_west(t, p0, p1)
    res = [compare(t[:, s], p0[:, s], p1[:, s], mean[:, s], n_boot=1000) for s in range(sims)]
    return {"measure": name, "share": share, "sims": sims, "mean_gain": np.mean([r["gain"] for r in res]),
            "p_interval_above_zero": np.mean([r["gain_lo"] > 0 for r in res]),
            "p_cw_rejects_5pct": float((cw > norm.ppf(0.95)).mean())}, cw


def later_windows(merged, kernel, usmpd, treasury):
    """Moves that start after the statement window closes. Benchmark: OLS on the rate change and
    the statement-window target and path surprises."""
    dates = pd.to_datetime(merged.date)
    C = merged[["rate_change_bps", "target", "path"]].to_numpy(float)
    outcomes = {}
    if treasury is not None:
        y = treasury.set_index("date")[["2 Yr", "10 Yr"]].dropna().sort_index()  # Treasury files are newest first
        if y.index.has_duplicates:
            raise ValueError("duplicate dates in the Treasury file")
        pos = y.index.get_indexer(dates)
        if (pos < 0).any():
            raise ValueError("meeting without a Treasury close")
        for h in (1, 5, 20):
            # a label must be known before the next meeting's forecast
            end = y.index[np.minimum(pos + h, len(y) - 1)]
            if not (end[:-1] < dates.iloc[1:]).all():
                raise ValueError(f"{h}-day window overlaps the next meeting")
            for c in y.columns:
                v = y[c].to_numpy()
                move = np.where(pos + h < len(y), v[np.minimum(pos + h, len(y) - 1)] - v[pos], np.nan)
                outcomes[f"{c.replace(' Yr', '-year')} yield, next {h} trading days"] = move * 100
    if usmpd is not None:
        pc = pd.read_excel(usmpd, sheet_name="Press Conferences")
        pc = pc.set_index(pd.to_datetime(pc["Date"]).dt.normalize()).reindex(dates)
        for c, label, scale in (("ED4", "4th futures contract", 100), ("UST2Y", "2-year yield", 100),
                                ("UST10Y", "10-year yield", 100), ("SPFUT", "S&P 500 futures", 1)):
            outcomes[f"{label}, press conference"] = pc[c].to_numpy(float) * scale
    rows = []
    for label, v in outcomes.items():
        ok = np.flatnonzero(np.isfinite(v))
        y, c = v[ok], C[ok]
        K = {q: kernel[ok[q]][np.ix_(ok[: q + 1], ok[: q + 1])] for q in range(T0, len(ok))}
        p0, p1 = ols(y, c)[:, 0], expanding(y, c, kernels=K)[:, 0]
        rows.append({"outcome": label, "n_oos": len(ok) - T0, **compare(y[T0:], p0, p1, running_mean(y)[:, 0])})
    return pd.DataFrame(rows)


def figure(reads, power, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, blue, orange = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    r = reads.sort_values("rate_change")
    a.barh(r.label, r.rate_change.clip(lower=0), height=0.55, color=blue)
    for k, v in enumerate(r.rate_change):
        a.text(max(v, 0) + 0.015, k, f"{round(v, 2) + 0:.2f}".replace("-", "−"), va="center", color=ink2, fontsize=9)
    a.set(xlim=(0, 1), xlabel="Out-of-sample R², rate change announced in the same statement")
    a.set_title("Can the measure read the decision?", loc="left", color=ink, fontsize=11)
    for name, color, label, dy in (("tfidf", blue, "TF-IDF, 8 dimensions\n(published design)", -4),
                                   ("ngram_level", orange, "All n-grams", 0)):
        p = power[power.measure == name]
        b.plot(p.share * 100, p.p_interval_above_zero * 100, "-o", color=color, lw=2, ms=6, mec="white")
        b.text(p.share.iloc[-1] * 100 + 1.5, p.p_interval_above_zero.iloc[-1] * 100 + dy, label, color=ink,
               fontsize=9, va="center")
    b.axhline(80, color=ink2, lw=1, ls=":")
    b.text(0, 82, "80% power", color=ink2, fontsize=9)
    b.set(xlim=(-1, 72), ylim=(0, 108), yticks=range(0, 101, 20), xticks=range(0, 51, 10),
          xlabel="Planted text signal, % of residual variance", ylabel="Simulations with interval above zero, %")
    b.set_title("Would the test notice a real signal?", loc="left", color=ink, fontsize=11)
    for ax in (a, b):
        ax.tick_params(colors=ink2, length=0, labelsize=9)
        ax.xaxis.label.set(color=ink2, fontsize=9)
        ax.yaxis.label.set(color=ink2, fontsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.set_axisbelow(True)
    b.grid(axis="y", color="#e1e0d9", lw=0.8)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=200)


LABELS = {"chrono": "ChronoBERT, 8 dimensions", "tfidf": "TF-IDF, 8 dimensions", "lda": "LDA, 8 topics",
          "revival": "Revival, 3 shares", "novelty": "Novelty, 2 measures",
          "unconstrained[CONTAMINATED]": "ModernBERT, 8 dims (contaminated)", "ngram_level": "All n-grams",
          "ngram_change": "All n-gram changes", "chrono_full": "ChronoBERT, 768 dimensions"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usmpd", type=Path, help="SF Fed USMPD.xlsx, for press-conference windows")
    ap.add_argument("--treasury", type=Path, help="daily par yields CSV with columns date, 2 Yr, 10 Yr")
    ap.add_argument("--embeddings", type=Path, help="embedding cache written by the full design")
    ap.add_argument("--registry", type=Path, default=ROOT / "data/interim/vintage_registry.json")
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    import matplotlib  # noqa: F401  (fail before the simulations, not after)
    args.output.mkdir(parents=True, exist_ok=True)

    cfg = load_config(ROOT / "config_fomc.yaml")
    ft = cfg.first_test
    docs = load_documents(INPUTS / "processed" / "documents.parquet")
    names = decision_feature_names(ft.decision_columns, ft.decision_categoricals)
    surprises = load_surprises(INPUTS / "surprises.csv", cfg.label_lag, cfg.timezone, dict(ft.decision_categoricals))
    store = Store(docs, surprises, target_column="path", decision_columns=names,
                  input_doc_types=cfg.events.input_doc_types, input_tolerance=cfg.input_tolerance, local_tz=cfg.timezone)
    events = store.schedule()
    inputs = [store.event_inputs(e) for e in events]
    texts, n = [x.text for x in inputs], len(events)
    D = np.array([x.decision_vector(names) for x in inputs], float)
    merged = pd.read_csv(ROOT / "fomc_phrases/outputs/merged_fomc.csv", dtype={"date": str})
    merged = merged[merged.in_sample].reset_index(drop=True)
    if merged.date.tolist() != [x.docs[0].doc_id[:10] for x in inputs]:
        raise ValueError("events and merged table are not aligned")
    y = merged.path.to_numpy()

    tf = cfg.tfidf
    table = pd.read_csv(INPUTS / "phrases.csv").set_index("doc_id")
    jobs = [("tfidf", TfidfFeaturizer(tf.max_features, tf.min_df, tf.svd_components, tf.refit), store),
            ("lda", LdaFeaturizer(**cfg.lda.model_dump()), store)]
    jobs += [(k, TableFeaturizer(k, {d: r.to_numpy(float) for d, r in table[c].iterrows()}), store)
             for k, c in cfg.phrases.measures.items()]
    kernel_jobs = [("ngram_level", ngram_level, texts, n), ("ngram_change", ngram_change, texts, n)]
    if args.embeddings:
        from pit_text.chunking import ChunkConfig
        from pit_text.embed import EmbeddingCache, EmbeddingFeaturizer, embed_documents
        from pit_text.vintages import load_registry, select_vintage

        def no_model(repo_id):
            raise RuntimeError(f"no cached embedding for {repo_id}; run the full design on the repaired text first")

        cache, chunks = EmbeddingCache(args.embeddings), ChunkConfig(window=cfg.chunking.window, stride=cfg.chunking.stride)
        registry = load_registry(args.registry)
        embed = lambda d, v: embed_documents(d, v, cache, chunks, cfg.embedding.pooling, no_model)  # noqa: E731
        k = cfg.embedding.pca_components
        # closures do not pickle, so these run here rather than in the pool
        local = [("chrono", EmbeddingFeaturizer("chrono", lambda a: select_vintage(a.t, registry), embed, k), store),
                 ("unconstrained[CONTAMINATED]", unconstrained_featurizer(cfg.unconstrained.model, embed, k), store)]
        emb = {}
        for i in range(T0, n):
            e = embed([x.docs[0] for x in inputs[: i + 1]], select_vintage(events[i].event_datetime, registry))
            emb[i] = np.stack([e[x.docs[0].doc_id].doc for x in inputs[: i + 1]]).astype(float)
        kernel_jobs.append(("chrono_full", bert_full, emb, n))
    else:
        local = []

    with ProcessPoolExecutor() as pool:
        feats_f, kerns_f = pool.map(compressed, jobs), pool.map(kernels_for, kernel_jobs)
        feats = dict(map(compressed, local))
        feats, kerns = {**dict(feats_f), **feats}, dict(kerns_f)
        print("features ready", flush=True)

        # 1. Content known to be in the statement, from its text alone
        stance = merged.stance_change.map({"tighter": 1, "looser": -1}).fillna(0)
        known = np.column_stack([merged.rate_change_bps, merged.target_upper, stance]).astype(float)
        reads, truth, mean = [], known[T0:], running_mean(known)
        for name in LABELS:
            if name in feats or name in kerns:
                p = expanding(known, features=feats.get(name), kernels=kerns.get(name))
                r2 = 1 - ((truth - p) ** 2).sum(0) / ((truth - mean) ** 2).sum(0)
                reads.append({"measure": name, "label": LABELS[name], **dict(zip(("rate_change", "rate_level", "stance"), r2))})
        reads = pd.DataFrame(reads)
        reads.to_csv(args.output / "reads_the_statement.csv", index=False, float_format="%.4f")
        print(reads.to_string(), flush=True)

        # 2. The path surprise against a benchmark with and without the stance codes read from the text
        gains, bench = [], running_mean(y)[:, 0]
        for control, C in (("rate change", D[:, :1]), ("rate change + stance", D)):
            for name in reads.measure:
                p0 = (expanding(y, C) if name in feats else ols(y, C))[:, 0]
                p1 = expanding(y, C, feats.get(name), kerns.get(name))[:, 0]
                gains.append({"benchmark": control, "measure": name, "label": LABELS[name],
                              **compare(y[T0:], p0, p1, bench)})
        gains = pd.DataFrame(gains)

        # 3. Power, and the Clark-West test's behaviour with no signal
        X = TfidfVectorizer(max_features=tf.max_features, min_df=tf.min_df, sublinear_tf=True, stop_words="english")
        u8 = np.linalg.svd(X.fit_transform(texts).toarray(), full_matrices=False)
        full = ngram_level(texts, n - 1)
        uf = np.linalg.svd(full - full.mean(0), full_matrices=False)
        bases = {"tfidf": u8[0][:, :8] * u8[1][:8], "ngram_level": uf[0] * uf[1]}
        jobs = [(m, s, args.sims, y, D, bases[m], feats.get(m), kerns.get(m), 0) for m in bases for s in SHARES]
        jobs += [(m, 0.0, args.sims, y, D, bases["tfidf"], feats.get(m), kerns.get(m), 0)
                 for m in reads.measure if m not in bases]
        sims = list(pool.map(simulate, jobs))
    power = pd.DataFrame([r for r, _ in sims])
    power.to_csv(args.output / "power.csv", index=False, float_format="%.4f")
    print(power.to_string(), flush=True)
    null = {r["measure"]: cw for r, cw in sims if r["share"] == 0}
    main_rows = gains.benchmark == "rate change + stance"
    gains.loc[main_rows, "cw_p_simulated"] = [
        (1 + (null[r.measure] >= r.cw_t).sum()) / (1 + args.sims) for r in gains[main_rows].itertuples()]
    gains.to_csv(args.output / "path_gains.csv", index=False, float_format="%.4f")
    print(gains.to_string(), flush=True)

    # 4. Moves that start after the statement window has closed
    treasury = pd.read_csv(args.treasury, parse_dates=["date"]) if args.treasury else None
    if treasury is not None or args.usmpd:
        later = later_windows(merged, kerns["ngram_level"], args.usmpd, treasury)
        later.to_csv(args.output / "later_windows.csv", index=False, float_format="%.4f")
        print(later.to_string(), flush=True)
    figure(reads, power, args.output / "design_audit.png")


if __name__ == "__main__":
    main()
