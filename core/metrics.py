"""Performance metrics for strategy simulations."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def drawdown(equity: pd.Series) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype="float64")
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max.replace(0, np.nan)
    return dd.fillna(0.0) * 100.0


def calc_pf(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    profits = trades.loc[trades["pnl"] > 0, "pnl"].sum()
    losses = trades.loc[trades["pnl"] < 0, "pnl"].sum()
    if losses == 0:
        return float("inf") if profits > 0 else 0.0
    return float(profits / abs(losses))


def calc_mar(equity: pd.Series, capital: float) -> float:
    if equity.empty or capital == 0:
        return 0.0
    total_return = (equity.iloc[-1] - capital) / capital
    dd = drawdown(equity)
    max_dd = abs(dd.min())
    if max_dd == 0:
        return float("inf") if total_return > 0 else 0.0
    return float(total_return / (max_dd / 100.0))


def calc_sharpe(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    mean = returns.mean()
    std = returns.std(ddof=0)
    if std == 0:
        return 0.0
    return float((mean / std) * math.sqrt(len(returns)))


def calc_sortino(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    downside = returns[returns < 0]
    denom = downside.std(ddof=0)
    if denom == 0:
        return 0.0
    return float((returns.mean() / denom) * math.sqrt(len(returns)))


def slot_matrix(trades: pd.DataFrame, windows: Iterable[str]) -> Dict[str, Dict[str, float]]:
    matrix: Dict[str, Dict[str, float]] = {}
    if trades.empty:
        return matrix
    grouped = trades.groupby("window_tag")
    for name, grp in grouped:
        matrix[name] = {
            "trades": int(len(grp)),
            "pnl": float(grp["pnl"].sum()),
            "winrate": float((grp["pnl"] > 0).mean() * 100),
        }
    for window in windows:
        matrix.setdefault(window, {"trades": 0, "pnl": 0.0, "winrate": 0.0})
    return matrix


def summarize_trades(trades: pd.DataFrame, capital: float) -> Dict[str, object]:
    if trades.empty:
        return {
            "pf": 0.0,
            "mar": 0.0,
            "dd": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "winrate": 0.0,
            "trades": 0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "avg_hold_min": 0.0,
            "exposure_pct": 0.0,
            "slot_matrix": {},
        }

    equity = capital + trades["pnl"].cumsum()
    dd_series = drawdown(equity)
    pf = calc_pf(trades)
    mar = calc_mar(equity, capital)
    returns = trades["pnl"] / capital
    sharpe = calc_sharpe(returns)
    sortino = calc_sortino(returns)
    winrate = float((trades["pnl"] > 0).mean() * 100)
    slot_names = sorted(trades["window_tag"].dropna().unique())
    matrix = slot_matrix(trades, slot_names)
    exposure_minutes = trades["hold_min"].sum()
    trading_minutes = 375  # 6.25 trading hours default
    exposure_pct = float((exposure_minutes / trading_minutes) * 100.0)
    summary = {
        "pf": float(pf),
        "mar": float(mar),
        "dd": float(dd_series.min()),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "winrate": winrate,
        "trades": int(len(trades)),
        "gross_pnl": float(trades["pnl"].sum()),
        "net_pnl": float(trades["pnl"].sum()),
        "avg_hold_min": float(trades["hold_min"].mean()),
        "exposure_pct": exposure_pct,
        "slot_matrix": matrix,
    }
    return summary


__all__ = [
    "drawdown",
    "calc_pf",
    "calc_mar",
    "calc_sharpe",
    "calc_sortino",
    "slot_matrix",
    "summarize_trades",
]
