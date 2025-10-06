"""Daily orchestration of backtests, storage, and tuning."""
from __future__ import annotations

import json
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from strategies.base import Strategy

from . import engine, metrics, registry
from .storage import append_manifest, write_summary, write_trades
from .tuner import OptunaTuner
from .utils import hash_dict

MarketLoader = Callable[[str, datetime], pd.DataFrame]


def _run_task(
    args: Tuple[str, datetime, Dict[str, object], MarketLoader],
) -> Tuple[str, datetime, pd.DataFrame, Dict[str, object]]:
    strategy_name, date, config, loader = args
    data = loader(strategy_name, date)
    strategy = registry.load(strategy_name)
    if data is None or data.empty:
        trades = pd.DataFrame(columns=[
            "timestamp_in",
            "timestamp_out",
            "side",
            "price_in",
            "price_out",
            "pnl",
            "pnl_pct",
            "fees",
            "reason_in",
            "reason_out",
            "hold_min",
            "window_tag",
        ])
        summary = metrics.summarize_trades(trades, float(config.get("capital", 100000)))
        summary.update({
            "strategy": strategy_name,
            "date": date.strftime("%Y-%m-%d"),
            "version": strategy.version,
            "tags": list(strategy.tags),
        })
    else:
        trades, summary = engine.run_strategy_day(strategy, date, data, config)
    write_trades(date, strategy_name, trades, config)
    write_summary(date, strategy_name, summary, config)
    append_manifest(date, strategy_name, status="done", params_hash=hash_dict(strategy.PARAMS), timings={}, config=config)
    return strategy_name, date, trades, summary


def daily_cycle(
    dates: Sequence[datetime],
    strategy_names: Sequence[str],
    config: Dict[str, object],
    workers: int,
    market_loader: MarketLoader,
    tune_flag: bool = False,
    tuner: OptunaTuner | None = None,
) -> pd.DataFrame:
    tasks = [(name, date, config, market_loader) for date in dates for name in strategy_names]
    results: List[Tuple[str, datetime, pd.DataFrame, Dict[str, object]]] = []

    if workers > 1:
        with Pool(processes=workers) as pool:
            for res in pool.imap_unordered(_run_task, tasks):
                results.append(res)
    else:
        for task in tasks:
            results.append(_run_task(task))

    summaries: List[Dict[str, object]] = []
    for name, date, trades, summary in results:
        summary = dict(summary)
        summary["strategy"] = name
        summary["date"] = date.strftime("%Y-%m-%d")
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    base_dir = Path(config.get("report", {}).get("outdir", "./results"))
    base_dir.mkdir(parents=True, exist_ok=True)

    for date in dates:
        day_mask = summary_df["date"] == date.strftime("%Y-%m-%d")
        day_summary = summary_df.loc[day_mask].to_dict(orient="records")
        path = base_dir / date.strftime("%Y-%m-%d") / "global_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(day_summary, fh, indent=2)

    league = summary_df.groupby("strategy").agg(
        {
            "pf": "mean",
            "mar": "mean",
            "dd": "mean",
            "sharpe": "mean",
            "trades": "sum",
            "winrate": "mean",
        }
    ).reset_index()
    league = league.sort_values(["mar", "pf"], ascending=[False, False])
    league_path = base_dir / "league_table.csv"
    league.to_csv(league_path, index=False)

    top = league.head(10)
    print("Top strategies by MAR and PF:")
    print(top[["strategy", "mar", "pf", "dd", "winrate", "trades"]])

    if tune_flag and tuner is not None:
        for name in strategy_names:
            dates_sorted = sorted(dates)
            if len(dates_sorted) < 5:
                continue
            split = len(dates_sorted) // 2
            train_windows = [dates_sorted[:split]]
            valid_windows = [dates_sorted[split:]]
            tuner.tune(name, train_windows, valid_windows, market_loader, config, n_trials=10)

    return league


__all__ = ["daily_cycle"]
