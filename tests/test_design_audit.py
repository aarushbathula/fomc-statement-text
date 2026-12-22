"""The audit's vectorised estimators match the frozen ones, and nothing after an event reaches its forecast."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from pit_text.models.expanding import fit_ridge, select_alpha

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


audit, staging = load("design_audit"), load("stage_fomc_inputs")
RNG = np.random.default_rng(0)
N = 60
X, C = RNG.normal(size=(N, 4)), RNG.normal(size=(N, 2))
Y = np.column_stack([X[:, 0] + RNG.normal(size=N), RNG.normal(size=N)])


def test_ridge_and_penalty_match_the_frozen_pipeline():
    rows = {i: X[: i + 1] for i in range(48, N)}
    got = audit.expanding(Y, C, rows)
    Z = np.hstack([C, X])
    for i in range(48, N):
        for k in range(2):
            alpha = select_alpha(Z[:i], Y[:i, k], audit.ALPHAS, 3)
            assert got[i - 48, k] == pytest.approx(fit_ridge(Z[:i], Y[:i, k], alpha)(Z[i:i + 1])[0], abs=1e-9)


def test_kernel_ridge_matches_partially_penalised_ridge():
    Zc, Zx = C - C.mean(0), (X - X.mean(0)) / X.std(0)
    ones = np.ones((N, 1))
    got = audit.kernel_ridge(Zx @ Zx.T, np.hstack([ones, Zc]), Y, Zx @ Zx.T, np.hstack([ones, Zc]))
    for a, alpha in enumerate(audit.ALPHAS):
        want = fit_ridge(np.hstack([C, X]), Y[:, 0], alpha, n_free=2)(np.hstack([C, X]))
        assert np.allclose(got[a, :, 0], want, atol=1e-7)


@pytest.mark.parametrize("build", [audit.ngram_level, audit.ngram_change])
def test_later_statements_and_outcomes_do_not_change_a_forecast(build):
    words = np.array("rates inflation raise lower risks growth patient gradual".split())
    texts = [" ".join(RNG.choice(words, 12)) for _ in range(N)]
    changed = texts[:50] + ["unseen words only"] * 10
    late = Y.copy()
    late[49:] += 100  # row 49's own outcome must not matter either
    forecasts = [audit.expanding(y[:50], C[:50], kernels={i: audit.to_kernel(build(t, i), i) for i in (48, 49)})
                 for t, y in ((texts, Y), (changed, late))]
    assert np.array_equal(*forecasts)


def test_repair_encoding_only_touches_the_fault():
    broken = "Committee’s".encode().decode("latin-1")
    assert staging.repair_encoding(broken) == "Committee’s"
    for clean in ("5-1/4 percent", "Committee’s", "café"):
        assert staging.repair_encoding(clean) == clean
