"""Option premium breakout strategy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import pandas as pd

from .base import IndicatorMixin, Strategy


@dataclass
class PremiumBreakoutStrategy(IndicatorMixin, Strategy):
    name: str = "premium_breakout"
    version: str = "1.0"
    tags: list[str] = field(default_factory=lambda: ["options", "breakout"])
    PARAMS: Dict[str, Any] = field(default_factory=lambda: {
        "lookback": 30,
        "sl_pct": 1.2,
        "tp_rr": 2.0,
        "timeout_min": 45,
        "volume_mult": 1.3,
    })

    def SPACE(self, trial: Any) -> Dict[str, Any]:
        return {
            "lookback": trial.suggest_int("lookback", 15, 60),
            "sl_pct": trial.suggest_float("sl_pct", 0.8, 2.0),
            "tp_rr": trial.suggest_float("tp_rr", 1.2, 3.5),
            "timeout_min": trial.suggest_int("timeout_min", 30, 120),
            "volume_mult": trial.suggest_float("volume_mult", 1.0, 2.0),
        }

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["rolling_high"] = df["high"].rolling(self.PARAMS["lookback"], min_periods=1).max()
        df["rolling_low"] = df["low"].rolling(self.PARAMS["lookback"], min_periods=1).min()
        df["avg_volume"] = df["volume"].rolling(20, min_periods=1).mean()
        return df

    def signals(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        df = df.copy()
        lb = int(params.get("lookback", self.PARAMS["lookback"]))
        df["rolling_high"] = df["high"].rolling(lb, min_periods=1).max()
        df["rolling_low"] = df["low"].rolling(lb, min_periods=1).min()
        df["avg_volume"] = df["volume"].rolling(20, min_periods=1).mean()
        volume_trigger = df["volume"] > df["avg_volume"] * params.get("volume_mult", 1.0)
        df["entry"] = 0
        df.loc[(df["close"] > df["rolling_high"]) & volume_trigger, "entry"] = 1
        df.loc[(df["close"] < df["rolling_low"]) & volume_trigger, "entry"] = -1
        df["sl_pct"] = params.get("sl_pct", self.PARAMS["sl_pct"])
        df["tp_rr"] = params.get("tp_rr", self.PARAMS["tp_rr"])
        df["timeout_min"] = params.get("timeout_min", self.PARAMS["timeout_min"])
        df["reason"] = "PremiumBreakout"
        return df[["timestamp", "entry", "sl_pct", "tp_rr", "timeout_min", "reason"]]


__all__ = ["PremiumBreakoutStrategy"]
