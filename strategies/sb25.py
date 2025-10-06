"""Spot Breakout SB25 strategy for NIFTY."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import pandas as pd

from .base import IndicatorMixin, Strategy


@dataclass
class SpotBreakoutSB25(IndicatorMixin, Strategy):
    name: str = "sb25"
    version: str = "1.0"
    tags: list[str] = field(default_factory=lambda: ["nifty", "breakout"])
    PARAMS: Dict[str, Any] = field(default_factory=lambda: {
        "sl_pct": 1.0,
        "tp_rr": 2.5,
        "timeout_min": 60,
        "slot_start": "09:30",
        "slot_mid": "10:30",
        "slot_mid2": "11:30",
        "slot_end": "13:30",
    })

    def SPACE(self, trial: Any) -> Dict[str, Any]:
        return {
            "sl_pct": trial.suggest_float("sl_pct", 0.6, 1.5),
            "tp_rr": trial.suggest_float("tp_rr", 1.5, 3.5),
            "timeout_min": trial.suggest_int("timeout_min", 45, 120),
        }

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["atr"] = self.atr(df, period=14)
        return df

    def signals(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        df = df.copy()
        slot_start = pd.to_datetime(df["timestamp"].dt.date.iloc[0].astype(str) + " " + params.get("slot_start", "09:30"))
        slot_mid = pd.to_datetime(df["timestamp"].dt.date.iloc[0].astype(str) + " " + params.get("slot_mid", "10:30"))
        slot_mid2 = pd.to_datetime(df["timestamp"].dt.date.iloc[0].astype(str) + " " + params.get("slot_mid2", "11:30"))
        slot_end = pd.to_datetime(df["timestamp"].dt.date.iloc[0].astype(str) + " " + params.get("slot_end", "13:30"))
        df["entry"] = 0
        morning = (df["timestamp"] >= slot_start) & (df["timestamp"] <= slot_mid)
        midday = (df["timestamp"] >= slot_mid2) & (df["timestamp"] <= slot_end)
        atr = self.atr(df, period=14)
        df.loc[morning & (df["close"] > df["open"] + 0.25 * atr), "entry"] = 1
        df.loc[midday & (df["close"] < df["open"] - 0.25 * atr), "entry"] = -1
        df["sl_pct"] = params.get("sl_pct", self.PARAMS["sl_pct"])
        df["tp_rr"] = params.get("tp_rr", self.PARAMS["tp_rr"])
        df["timeout_min"] = params.get("timeout_min", self.PARAMS["timeout_min"])
        df["reason"] = "SB25"
        return df[["timestamp", "entry", "sl_pct", "tp_rr", "timeout_min", "reason"]]


__all__ = ["SpotBreakoutSB25"]
