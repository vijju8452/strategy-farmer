"""CLI entrypoint for running strategy backtests."""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from core import registry, scheduler
from core.tuner import OptunaTuner
from core.utils import deterministic_random, load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-strategy dry-run simulations")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--tune", choices=["yes", "no"], default="no", help="Enable parameter tuning")
    parser.add_argument("--strategies", default="all", help="Comma-separated list or 'all'")
    return parser.parse_args()


def load_configs() -> Dict[str, object]:
    sim = load_yaml(Path("configs/sim.yaml"))
    tune = load_yaml(Path("configs/tune.yaml"))
    sim["tuning"] = tune
    return sim


def load_universe() -> Dict[str, object]:
    return load_yaml(Path("configs/universe.yaml"))


MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"


def synthetic_market_loader(strategy_name: str, date: datetime) -> pd.DataFrame:
    """Generate deterministic synthetic OHLCV data for the given date."""
    key = f"{strategy_name}-{date.strftime('%Y%m%d')}"
    seed = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)
    minutes = pd.date_range(f"{date.date()} {MARKET_OPEN}", f"{date.date()} {MARKET_CLOSE}", freq="1min")
    base_price = 100 + (seed % 50)
    noise = deterministic_random(seed, len(minutes)).cumsum() * 0.05
    close = base_price + noise
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + np.abs(deterministic_random(seed + 1, len(minutes))) * 0.1
    low = np.minimum(open_, close) - np.abs(deterministic_random(seed + 2, len(minutes))) * 0.1
    volume = np.abs(deterministic_random(seed + 3, len(minutes))) * 1000 + 5000
    df = pd.DataFrame(
        {
            "timestamp": minutes,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    return df


def main() -> None:
    args = parse_args()
    config = load_configs()
    universe = load_universe()

    start_date = datetime.strptime(args.start, "%Y-%m-%d")
    end_date = datetime.strptime(args.end, "%Y-%m-%d")
    dates = pd.date_range(start_date, end_date, freq="D")

    available = registry.list_strategies()
    if args.strategies == "all":
        selected = [name for name, _, _, _ in available]
    else:
        requested = set(item.strip() for item in args.strategies.split(","))
        selected = [name for name, _, _, _ in available if name in requested]
        missing = requested - set(selected)
        if missing:
            raise ValueError(f"Unknown strategies: {', '.join(sorted(missing))}")

    if not selected:
        raise ValueError("No strategies selected")

    print(f"Running strategies: {selected}")
    print(f"Dates: {dates[0].date()} to {dates[-1].date()}")

    tuner = None
    if args.tune == "yes":
        tune_cfg = config.get("tuning", {})
        tuner = OptunaTuner(seed=int(tune_cfg.get("seed", 42)))

    league = scheduler.daily_cycle(
        dates=dates,
        strategy_names=selected,
        config=config,
        workers=args.workers,
        market_loader=synthetic_market_loader,
        tune_flag=args.tune == "yes",
        tuner=tuner,
    )

    print("League table saved to results/league_table.csv")
    print(league.head())


if __name__ == "__main__":  # pragma: no cover
    main()
