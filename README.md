# Multi-Strategy Dry-Run Optimizer

This project provides a production-ready dry-run environment capable of stress testing dozens of rule-based intraday strategies for F&O options and stocks in parallel. The framework auto-discovers strategies, runs fully deterministic vectorized backtests, records every trade, computes portfolio analytics, and performs Optuna-powered walk-forward tuning.

## Features

- **Strategy registry** with automatic discovery of new strategies dropped into `strategies/`.
- **Intraday simulator** that enforces slippage, fees, stop-loss, take-profit, and timeouts.
- **Comprehensive metrics** including profit factor, MAR, drawdown, Sharpe, Sortino, exposure, and slot matrices.
- **Persistent storage** to Parquet/CSV, JSON, and optional DuckDB analytics warehouse.
- **Daily scheduler** to run 50+ strategies across any date range with multiprocessing.
- **Walk-forward tuner** backed by Optuna with safety checks against performance degradation.
- **Synthetic data loader** for offline smoke testing; swap with a live market data adapter for production.

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pandas numpy pyyaml optuna duckdb
```

### Run Backtests

```bash
python run_all.py --start 2025-09-29 --end 2025-10-03 --workers 4 --tune no --strategies all
```

### Run With Tuning Enabled

```bash
python run_all.py --start 2025-09-29 --end 2025-10-03 --workers 4 --tune yes --strategies all
```

### Generate Reports

```bash
python report.py
```

## Project Layout

```
project/
  core/
    registry.py
    engine.py
    metrics.py
    storage.py
    tuner.py
    scheduler.py
    utils.py
  strategies/
    base.py
    orb15.py
    bb_fade.py
    vwap_break.py
    premium_breakout.py
    sb25.py
  configs/
    sim.yaml
    universe.yaml
    tune.yaml
  results/
    ... generated output ...
  run_all.py
  report.py
```

## Extending

1. Create a new file under `strategies/` inheriting from `Strategy`.
2. Implement `indicators`, `signals`, and optionally `exits`.
3. Re-run `python run_all.py ...`; the registry will discover the new strategy automatically.

## Data Integration

The included synthetic loader is deterministic for testing purposes. Replace `synthetic_market_loader` inside `run_all.py` with a loader that fetches actual minute-level OHLCV data per strategy/date pair to integrate with live or historical feeds.

## License

MIT
