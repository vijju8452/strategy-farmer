"""Bollinger Band Fade strategy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import pandas as pd

from .base import IndicatorMixin, Strategy


@dataclass
class BollingerFadeStrategy(IndicatorMixin, Strategy):
    name: str = "bb_fade"
    version: str = "1.0"
    tags: list[str] = field(default_factory=lambda: ["mean-reversion", "intraday"])
    PARAMS: Dict[str, Any] = field(default_factory=lambda: {
        "bb_period": 20,
        "bb_std": 2.0,
        "sl_pct": 0.7,
        "tp_rr": 1.5,
        "timeout_min": 90,
        "rsi_filter": 30,
    })

    def SPACE(self, trial: Any) -> Dict[str, Any]:
        return {
            "bb_period": trial.suggest_int("bb_period", 14, 30),
            "bb_std": trial.suggest_float("bb_std", 1.5, 3.5),
            "sl_pct": trial.suggest_float("sl_pct", 0.4, 1.2),
            "tp_rr": trial.suggest_float("tp_rr", 1.0, 2.5),
            "timeout_min": trial.suggest_int("timeout_min", 45, 180),
            "rsi_filter": trial.suggest_int("rsi_filter", 20, 45),
        }

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        bb = self.bollinger(df["close"], period=int(self.PARAMS["bb_period"]), std_dev=float(self.PARAMS["bb_std"]))
        df = df.join(bb)
        df["rsi"] = self.rsi(df["close"], period=14)
        return df

    def signals(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        df = df.copy()
        period = int(params.get("bb_period", self.PARAMS["bb_period"]))
        std = float(params.get("bb_std", self.PARAMS["bb_std"]))
        bb = self.bollinger(df["close"], period=period, std_dev=std)
        df = df.join(bb, rsuffix="_sig")
        df["rsi"] = self.rsi(df["close"], period=14)
        df["entry"] = 0
        long_cond = (df["low"] <= df["bb_lower_sig"]) & (df["rsi"] < params.get("rsi_filter", 30))
        short_cond = (df["high"] >= df["bb_upper_sig"]) & (df["rsi"] > (100 - params.get("rsi_filter", 30)))
        df.loc[long_cond, "entry"] = 1
        df.loc[short_cond, "entry"] = -1
        df["sl_pct"] = params.get("sl_pct", self.PARAMS["sl_pct"])
        df["tp_rr"] = params.get("tp_rr", self.PARAMS["tp_rr"])
        df["timeout_min"] = params.get("timeout_min", self.PARAMS["timeout_min"])
        df["reason"] = "BBFade"
        return df[["timestamp", "entry", "sl_pct", "tp_rr", "timeout_min", "reason"]]


__all__ = ["BollingerFadeStrategy"]
