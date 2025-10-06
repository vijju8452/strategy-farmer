"""VWAP breakout strategy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import pandas as pd

from .base import IndicatorMixin, Strategy


@dataclass
class VWAPBreakStrategy(IndicatorMixin, Strategy):
    name: str = "vwap_break"
    version: str = "1.0"
    tags: list[str] = field(default_factory=lambda: ["trend", "vwap"])
    PARAMS: Dict[str, Any] = field(default_factory=lambda: {
        "ema_fast": 21,
        "ema_slow": 55,
        "volume_mult": 1.1,
        "sl_pct": 0.6,
        "tp_rr": 2.5,
        "timeout_min": 120,
    })

    def SPACE(self, trial: Any) -> Dict[str, Any]:
        return {
            "ema_fast": trial.suggest_int("ema_fast", 8, 34),
            "ema_slow": trial.suggest_int("ema_slow", 34, 89),
            "volume_mult": trial.suggest_float("volume_mult", 1.0, 2.0),
            "sl_pct": trial.suggest_float("sl_pct", 0.4, 1.2),
            "tp_rr": trial.suggest_float("tp_rr", 1.5, 3.5),
            "timeout_min": trial.suggest_int("timeout_min", 60, 180),
        }

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["vwap"] = self.vwap(df)
        df["ema_fast"] = self.ema(df["close"], span=self.PARAMS["ema_fast"])
        df["ema_slow"] = self.ema(df["close"], span=self.PARAMS["ema_slow"])
        df["avg_volume"] = df["volume"].rolling(30, min_periods=1).mean()
        return df

    def signals(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        df = df.copy()
        df["vwap"] = self.vwap(df)
        df["ema_fast"] = self.ema(df["close"], span=params.get("ema_fast", self.PARAMS["ema_fast"]))
        df["ema_slow"] = self.ema(df["close"], span=params.get("ema_slow", self.PARAMS["ema_slow"]))
        df["avg_volume"] = df["volume"].rolling(30, min_periods=1).mean()
        df["entry"] = 0
        volume_trigger = df["volume"] > df["avg_volume"] * params.get("volume_mult", 1.1)
        long_cond = (df["close"] > df["vwap"]) & (df["ema_fast"] > df["ema_slow"]) & volume_trigger
        short_cond = (df["close"] < df["vwap"]) & (df["ema_fast"] < df["ema_slow"]) & volume_trigger
        df.loc[long_cond, "entry"] = 1
        df.loc[short_cond, "entry"] = -1
        df["sl_pct"] = params.get("sl_pct", self.PARAMS["sl_pct"])
        df["tp_rr"] = params.get("tp_rr", self.PARAMS["tp_rr"])
        df["timeout_min"] = params.get("timeout_min", self.PARAMS["timeout_min"])
        df["reason"] = "VWAPBreak"
        return df[["timestamp", "entry", "sl_pct", "tp_rr", "timeout_min", "reason"]]


__all__ = ["VWAPBreakStrategy"]
