"""Intraday dry-run simulator for rule-based strategies."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from strategies.base import Strategy

from . import metrics
from .utils import FeeModel, apply_slippage, compute_window_tags, ensure_dir, time_in_windows


def _prepare_df(market_data: pd.DataFrame) -> pd.DataFrame:
    df = market_data.copy()
    if "timestamp" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={"index": "timestamp"})
        else:
            raise ValueError("market_data must have 'timestamp' column or DatetimeIndex")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def run_strategy_day(
    strategy: Strategy,
    date: datetime,
    market_data: pd.DataFrame,
    config: Dict[str, object],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = _prepare_df(market_data)
    df = strategy.indicators(df)
    params = dict(strategy.PARAMS)
    signals = strategy.signals(df, params)
    df = df.merge(signals, on="timestamp", how="left", suffixes=("", "_sig"))
    extra = strategy.exits(df.copy(), params)
    if "exit_signal" in extra.columns:
        df["exit_signal"] = extra["exit_signal"]
    if "exit_reason" in extra.columns:
        df["exit_reason"] = extra["exit_reason"]
    df["entry"] = df["entry"].fillna(0)
    df["sl_pct"] = df["sl_pct"].fillna(params.get("sl_pct", 1.0))
    df["tp_rr"] = df["tp_rr"].fillna(params.get("tp_rr", 2.0))
    df["timeout_min"] = df["timeout_min"].fillna(params.get("timeout_min", 60))
    df["reason"] = df["reason"].fillna("signal")

    capital = float(config.get("capital", 100000))
    fee_cfg = config.get("fees", {"per_closed_trade": 0.0, "profit_commission_pct": 0.0})
    fee_model = FeeModel(
        per_closed_trade=float(fee_cfg.get("per_closed_trade", 0.0)),
        profit_commission_pct=float(fee_cfg.get("profit_commission_pct", 0.0)),
    )
    slippage_bps = float(config.get("slippage_bps", 0.0))
    risk_cfg = config.get("risk", {})
    max_daily_loss_pct = float(risk_cfg.get("max_daily_loss_pct", 100.0))
    max_concurrent = int(risk_cfg.get("max_concurrent_trades", 1))
    time_windows = compute_window_tags(config.get("time_windows", []))

    position = 0
    entry_price = 0.0
    entry_time = None
    sl_price = 0.0
    tp_price = 0.0
    timeout = None
    reason_in = ""
    open_trades = 0

    equity = capital
    peak_equity = capital
    min_drawdown = 0.0
    deferred_profit = 0.0

    trades = []
    prev_signal = 0

    for _, row in df.iterrows():
        ts: pd.Timestamp = row["timestamp"]
        price_close = float(row["close"])
        signal = int(row.get("entry", 0))

        if position == 0 and open_trades < max_concurrent:
            if signal != 0 and prev_signal == 0:
                side = signal
                entry_price = apply_slippage(price_close, side, slippage_bps)
                entry_time = ts
                sl_pct = float(row.get("sl_pct", params.get("sl_pct", 1.0)))
                tp_rr = float(row.get("tp_rr", params.get("tp_rr", 2.0)))
                timeout = entry_time + pd.Timedelta(minutes=float(row.get("timeout_min", params.get("timeout_min", 60))))
                risk_amount = entry_price * (sl_pct / 100.0)
                if side > 0:
                    sl_price = entry_price - risk_amount
                    tp_price = entry_price + risk_amount * tp_rr
                else:
                    sl_price = entry_price + risk_amount
                    tp_price = entry_price - risk_amount * tp_rr
                reason_in = row.get("reason", "signal")
                position = side
                open_trades += 1
        else:
            exit_reason = None
            exit_price = price_close
            high = float(row["high"])
            low = float(row["low"])

            if position > 0:
                if low <= sl_price:
                    exit_price = sl_price
                    exit_reason = "stop_loss"
                elif high >= tp_price:
                    exit_price = tp_price
                    exit_reason = "take_profit"
            else:
                if high >= sl_price:
                    exit_price = sl_price
                    exit_reason = "stop_loss"
                elif low <= tp_price:
                    exit_price = tp_price
                    exit_reason = "take_profit"

            if exit_reason is None and timeout is not None and ts >= timeout:
                exit_reason = "timeout"
            if exit_reason is None and row.get("exit_signal", 0):
                exit_reason = str(row.get("exit_reason", "forced"))

            if exit_reason is not None:
                exit_price = apply_slippage(exit_price, -position, slippage_bps)
                pnl = (exit_price - entry_price) * position
                fees = fee_model.fees(pnl)
                net_pnl = pnl - fees
                hold_minutes = int(((ts - entry_time).total_seconds()) // 60) if entry_time else 0
                tag = time_in_windows(entry_time, time_windows) if entry_time else "off"
                trades.append(
                    {
                        "timestamp_in": entry_time,
                        "timestamp_out": ts,
                        "side": position,
                        "price_in": entry_price,
                        "price_out": exit_price,
                        "pnl": net_pnl,
                        "pnl_pct": (net_pnl / capital) * 100 if capital else 0.0,
                        "fees": fees,
                        "reason_in": reason_in,
                        "reason_out": exit_reason,
                        "hold_min": hold_minutes,
                        "window_tag": tag,
                    }
                )
                if net_pnl < 0:
                    equity += net_pnl
                else:
                    deferred_profit += net_pnl
                peak_equity = max(peak_equity, equity)
                if peak_equity > 0:
                    dd = (equity - peak_equity) / peak_equity * 100
                    min_drawdown = min(min_drawdown, dd)
                position = 0
                open_trades = 0
                if (capital - equity) / capital * 100 >= max_daily_loss_pct:
                    break
        prev_signal = signal

    if position != 0 and entry_time is not None:
        last_row = df.iloc[-1]
        ts = last_row["timestamp"]
        exit_price = apply_slippage(float(last_row["close"]), -position, slippage_bps)
        pnl = (exit_price - entry_price) * position
        fees = fee_model.fees(pnl)
        net_pnl = pnl - fees
        hold_minutes = int(((ts - entry_time).total_seconds()) // 60)
        tag = time_in_windows(entry_time, time_windows)
        trades.append(
            {
                "timestamp_in": entry_time,
                "timestamp_out": ts,
                "side": position,
                "price_in": entry_price,
                "price_out": exit_price,
                "pnl": net_pnl,
                "pnl_pct": (net_pnl / capital) * 100 if capital else 0.0,
                "fees": fees,
                "reason_in": reason_in,
                "reason_out": "eod",
                "hold_min": hold_minutes,
                "window_tag": tag,
            }
        )
        if net_pnl < 0:
            equity += net_pnl
        else:
            deferred_profit += net_pnl
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0:
            dd = (equity - peak_equity) / peak_equity * 100
            min_drawdown = min(min_drawdown, dd)

    equity += deferred_profit

    trades_df = pd.DataFrame(trades)
    summary = metrics.summarize_trades(trades_df, capital)
    expected_slots = [f"slot_{idx+1}" for idx in range(len(time_windows))]
    summary["slot_matrix"] = metrics.slot_matrix(trades_df, expected_slots)
    summary.update(
        {
            "strategy": strategy.name,
            "date": date.strftime("%Y-%m-%d"),
            "version": strategy.version,
            "tags": list(strategy.tags),
        }
    )
    return trades_df, summary


__all__ = ["run_strategy_day"]
