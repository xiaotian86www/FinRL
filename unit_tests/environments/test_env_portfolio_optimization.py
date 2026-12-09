from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def workdir(name):
    path = Path(".tmp") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_df(n_dates=2):
    rows = []
    for date in pd.date_range("2020-01-01", periods=n_dates):
        for tic in ("A", "B"):
            rows.append({"date": date, "tic": tic, "close": 10.0})
    return pd.DataFrame(rows)


def make_env(name, fee_model, fee_pct, n_dates=2):
    return PortfolioOptimizationEnv(
        make_df(n_dates),
        initial_amount=1000.0,
        comission_fee_model=fee_model,
        comission_fee_pct=fee_pct,
        features=["close"],
        valuation_feature="close",
        time_window=1,
        normalize_df=None,
        cwd=workdir(name),
    )


def test_wvm_charges_the_configured_percentage():
    env = make_env("poe-wvm", "wvm", 0.01)
    env.reset()

    # Half of the portfolio is traded from cash into stock A.
    env.step(np.array([0.5, 0.5, 0.0], dtype=np.float32))

    # 50% of 1000 is traded, 1% of that is 5.  Before the fix the wvm
    # branch charged the full traded notional, leaving 500.
    assert env._asset_memory["final"][-1] == pytest.approx(995.0)


def test_wvm_with_zero_pct_is_free():
    env = make_env("poe-wvm-zero", "wvm", 0.0)
    env.reset()
    env.step(np.array([0.5, 0.5, 0.0], dtype=np.float32))
    assert env._asset_memory["final"][-1] == pytest.approx(1000.0)


def test_none_fee_model_ignores_pct():
    env = make_env("poe-none", None, 0.01)
    env.reset()
    env.step(np.array([0.5, 0.5, 0.0], dtype=np.float32))
    assert env._asset_memory["final"][-1] == pytest.approx(1000.0)


def test_trf_charges_on_a_sell():
    env = make_env("poe-trf", "trf", 0.01, n_dates=3)
    env.reset()
    env.step(np.array([0.5, 0.5, 0.0], dtype=np.float32))
    initial_after_buy = env._asset_memory["final"][-1]

    env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))

    assert initial_after_buy == pytest.approx(1000.0)
    assert env._asset_memory["final"][-1] < initial_after_buy
