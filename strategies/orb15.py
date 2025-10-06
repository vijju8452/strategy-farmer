"""15-minute Opening Range Breakout strategy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import pandas as pd

from .base import IndicatorMixin, Strategy


@dataclass
class ORB15Strategy(IndicatorMixin, Strategy):
    name: str = "orb15"
    version: str = "1.0"
    tags: list[str] = field(default_factory=lambda: ["intraday", "breakout"])
    PARAMS: Dict[str, Any] = field(default_factory=lambda: {
        "volume_mult": 1.2,
        "sl_pct": 0.8,
        "tp_rr": 2.0,
        "timeout_min": 75,
    })

    def SPACE(self, trial: Any) -> Dict[str, Any]:
        return {
            "volume_mult": trial.suggest_float("volume_mult", 1.0, 2.0),
            "sl_pct": trial.suggest_float("sl_pct", 0.4, 1.5),
            "tp_rr": trial.suggest_float("tp_rr", 1.2, 3.0),
            "timeout_min": trial.suggest_int("timeout_min", 45, 180),
        }

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["vwap"] = self.vwap(df)
        df["avg_volume"] = df["volume"].rolling(30, min_periods=1).mean()
        return df

    def signals(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        df = df.copy()
        start = df["timestamp"].iloc[0]
        breakout_end = start + pd.Timedelta(minutes=15)
        mask = df["timestamp"] <= breakout_end
        orb_high = df.loc[mask, "high"].max()
        orb_low = df.loc[mask, "low"].min()
        df["orb_high"] = orb_high
        df["orb_low"] = orb_low
        df["entry"] = 0
        volume_trigger = df["volume"] > (df["avg_volume"] * params.get("volume_mult", 1.0))
        df.loc[(df["timestamp"] > breakout_end) & (df["high"] >= orb_high) & volume_trigger, "entry"] = 1
        df.loc[(df["timestamp"] > breakout_end) & (df["low"] <= orb_low) & volume_trigger, "entry"] = -1
        df["sl_pct"] = params.get("sl_pct", self.PARAMS["sl_pct"])
        df["tp_rr"] = params.get("tp_rr", self.PARAMS["tp_rr"])
        df["timeout_min"] = params.get("timeout_min", self.PARAMS["timeout_min"])
        df["reason"] = "ORB"
        return df[["timestamp", "entry", "sl_pct", "tp_rr", "timeout_min", "reason"]]


__all__ = ["ORB15Strategy"]
