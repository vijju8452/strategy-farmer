"""Utility helpers shared across the project."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class FeeModel:
    per_closed_trade: float
    profit_commission_pct: float

    def fees(self, pnl: float) -> float:
        commission = max(pnl, 0.0) * (self.profit_commission_pct / 100.0)
        return self.per_closed_trade + commission


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def hash_dict(d: Dict[str, object]) -> str:
    data = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(data).hexdigest()


def time_in_windows(ts: pd.Timestamp, windows: Iterable[Tuple[time, time]]) -> str:
    for idx, (start, end) in enumerate(windows):
        if start <= ts.time() <= end:
            return f"slot_{idx+1}"
    return "off"


def apply_slippage(price: float, side: int, bps: float) -> float:
    adj = price * (bps / 10000.0)
    if side > 0:
        return price + adj
    elif side < 0:
        return price - adj
    return price


def load_yaml(path: Path) -> Dict[str, object]:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def daterange(start: datetime, end: datetime) -> List[datetime]:
    dates = []
    cur = start
    while cur <= end:
        dates.append(cur)
        cur += pd.Timedelta(days=1)
    return dates


def compute_window_tags(config_windows: List[Dict[str, str]]) -> List[Tuple[time, time]]:
    result = []
    for window in config_windows:
        start = datetime.strptime(window["start"], "%H:%M").time()
        end = datetime.strptime(window["end"], "%H:%M").time()
        result.append((start, end))
    return result


def deterministic_random(seed: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(size)
