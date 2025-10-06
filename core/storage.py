"""Result storage utilities for simulations and tuning."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .utils import ensure_dir

try:  # optional duckdb integration
    import duckdb  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    duckdb = None


def _base_dir(config: Dict[str, object]) -> Path:
    outdir = Path(config.get("report", {}).get("outdir", "./results"))  # type: ignore[arg-type]
    ensure_dir(outdir)
    return outdir


def _daily_dir(date: datetime, config: Dict[str, object]) -> Path:
    base = _base_dir(config)
    day_dir = base / date.strftime("%Y-%m-%d")
    ensure_dir(day_dir)
    return day_dir


def write_trades(date: datetime, strategy: str, trades: pd.DataFrame, config: Optional[Dict[str, object]] = None) -> Path:
    config = config or {}
    day_dir = _daily_dir(date, config)
    trades_dir = day_dir / "trades"
    ensure_dir(trades_dir)
    path = trades_dir / f"{strategy}.parquet"
    try:
        trades.to_parquet(path)
    except Exception:
        fallback = path.with_suffix(".csv")
        trades.to_csv(fallback, index=False)
        path = fallback
    if duckdb is not None and not trades.empty:
        _write_duckdb("trades", trades.assign(strategy=strategy, date=date.strftime("%Y-%m-%d")), config)
    return path


def write_summary(date: datetime, strategy: str, summary: Dict[str, object], config: Optional[Dict[str, object]] = None) -> Path:
    config = config or {}
    day_dir = _daily_dir(date, config)
    summaries_dir = day_dir / "summaries"
    ensure_dir(summaries_dir)
    path = summaries_dir / f"{strategy}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    if duckdb is not None:
        _write_duckdb("summaries", pd.DataFrame([summary]), config)
    return path


def append_manifest(
    date: datetime,
    strategy: str,
    status: str,
    params_hash: str,
    timings: Dict[str, float],
    config: Optional[Dict[str, object]] = None,
) -> Path:
    config = config or {}
    base = _base_dir(config)
    path = base / "manifest.jsonl"
    record = {
        "date": date.strftime("%Y-%m-%d"),
        "strategy": strategy,
        "status": status,
        "params_hash": params_hash,
        "timings": timings,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    if duckdb is not None:
        _write_duckdb("runs", pd.DataFrame([record]), config)
    return path


def _write_duckdb(table: str, df: pd.DataFrame, config: Dict[str, object]) -> None:
    base = _base_dir(config)
    db_path = base / "analytics.duckdb"
    conn = duckdb.connect(str(db_path))  # type: ignore[misc]
    try:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table} AS SELECT * FROM df LIMIT 0")
    except Exception:
        pass
    conn.register("df", df)
    conn.execute(f"INSERT INTO {table} SELECT * FROM df")
    conn.close()


__all__ = ["write_trades", "write_summary", "append_manifest"]
