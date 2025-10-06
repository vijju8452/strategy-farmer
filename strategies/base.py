"""Base strategy definitions and technical indicator mixins."""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


@dataclass
class Strategy(abc.ABC):
    """Abstract base class for rule-based strategies."""

    name: str = "base"
    version: str = "0.0"
    tags: List[str] = field(default_factory=list)
    PARAMS: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tags = list(self.tags)

    # --- Optuna search space -------------------------------------------------
    @abc.abstractmethod
    def SPACE(self, trial: Any) -> Dict[str, Any]:
        """Return the parameter search space for Optuna."""

    # --- Processing steps ----------------------------------------------------
    @abc.abstractmethod
    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute indicators in-place and return dataframe."""

    @abc.abstractmethod
    def signals(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Generate signal columns required by the simulator."""

    def exits(self, df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Optional hook for additional exit logic."""
        return df

    def meta(self) -> Dict[str, Any]:
        return {"tags": self.tags, "version": self.version}


class IndicatorMixin:
    """Collection of indicator helper methods leveraging pandas/numpy only."""

    @staticmethod
    def ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def vwap(df: pd.DataFrame) -> pd.Series:
        pv = (df["close"] * df["volume"]).cumsum()
        vv = df["volume"].replace(0, np.nan).cumsum()
        return pv / vv

    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift(1))
        low_close = np.abs(df["low"] - df["close"].shift(1))
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(window=period, min_periods=1).mean()

    @staticmethod
    def rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        up = np.where(delta > 0, delta, 0.0)
        down = np.where(delta < 0, -delta, 0.0)
        roll_up = pd.Series(up, index=series.index).rolling(period, min_periods=period).mean()
        roll_down = pd.Series(down, index=series.index).rolling(period, min_periods=period).mean()
        rs = roll_up / roll_down.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def bollinger(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
        ma = series.rolling(window=period, min_periods=period).mean()
        std = series.rolling(window=period, min_periods=period).std(ddof=0)
        upper = ma + std_dev * std
        lower = ma - std_dev * std
        return pd.DataFrame({"bb_mid": ma, "bb_upper": upper, "bb_lower": lower}, index=series.index)

    @staticmethod
    def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        plus_dm = df["high"].diff()
        minus_dm = df["low"].diff().abs()
        plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
        minus_dm = np.where((minus_dm > plus_dm) & (df["low"].diff() < 0), minus_dm, 0.0)
        tr = IndicatorMixin.atr(df, period)
        plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / tr)
        minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / tr)
        dx = (np.abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
        return dx.ewm(alpha=1/period, adjust=False).mean()


__all__ = ["Strategy", "IndicatorMixin"]
