"""Parameter tuning using Optuna with walk-forward validation."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

import optuna
import pandas as pd

from strategies.base import Strategy

from . import engine, metrics, registry
from .storage import append_manifest
from .utils import ensure_dir, hash_dict

MarketLoader = Callable[[str, datetime], pd.DataFrame]


class OptunaTuner:
    def __init__(self, seed: int = 42, log_dir: Path | None = None) -> None:
        self.seed = seed
        self.log_dir = log_dir or Path("results/tuning")
        ensure_dir(self.log_dir)

    def _evaluate(
        self,
        strategy_name: str,
        params: Dict[str, object],
        windows: Sequence[Sequence[datetime]],
        market_loader: MarketLoader,
        config: Dict[str, object],
    ) -> Dict[str, object]:
        trades_frames: List[pd.DataFrame] = []
        for window in windows:
            for date in window:
                data = market_loader(strategy_name, date)
                if data is None or data.empty:
                    continue
                strategy = registry.load(strategy_name)
                strategy.PARAMS = dict(params)
                trades, _ = engine.run_strategy_day(strategy, date, data, config)
                if trades.empty:
                    continue
                trades["date"] = date.strftime("%Y-%m-%d")
                trades_frames.append(trades)
        if not trades_frames:
            return {
                "pf": 0.0,
                "mar": 0.0,
                "dd": 0.0,
                "sharpe": 0.0,
                "trades": 0,
            }
        combined = pd.concat(trades_frames, ignore_index=True)
        summary = metrics.summarize_trades(combined, float(config.get("capital", 100000)))
        summary["trades"] = int(len(combined))
        return summary

    def tune(
        self,
        strategy_name: str,
        train_windows: Sequence[Sequence[datetime]],
        valid_windows: Sequence[Sequence[datetime]],
        market_loader: MarketLoader,
        config: Dict[str, object],
        n_trials: int = 25,
    ) -> Dict[str, object]:
        strategy = registry.load(strategy_name)
        base_params = dict(strategy.PARAMS)
        capital = float(config.get("capital", 100000))
        tune_config = config.get("tuning", {})
        min_trades = int(tune_config.get("min_trades", 10))
        min_pf = float(tune_config.get("min_pf", 1.2))

        baseline = self._evaluate(strategy_name, base_params, valid_windows, market_loader, config)
        best_mar = float(baseline.get("mar", 0.0))
        best_params = dict(base_params)

        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        log_path = self.log_dir / f"{strategy_name}_trials.jsonl"

        def objective(trial: optuna.Trial) -> float:
            sampled = strategy.SPACE(trial)
            params = dict(base_params)
            params.update(sampled)
            summary = self._evaluate(strategy_name, params, valid_windows, market_loader, config)
            trade_count = summary.get("trades", 0)
            pf_val = summary.get("pf", 0.0)
            mar_val = summary.get("mar", 0.0)
            if trade_count < min_trades or pf_val < min_pf:
                mar_val = -1.0
            record = {
                "trial": trial.number,
                "params": params,
                "summary": summary,
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=float) + "\n")
            return float(mar_val)

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        for trial in study.best_trials:
            summary = self._evaluate(strategy_name, {**base_params, **trial.params}, valid_windows, market_loader, config)
            mar_val = float(summary.get("mar", 0.0))
            if mar_val > best_mar and summary.get("pf", 0.0) >= min_pf and summary.get("trades", 0) >= min_trades:
                best_mar = mar_val
                best_params = {**base_params, **trial.params}

        if best_params != base_params and best_mar > baseline.get("mar", 0.0):
            override_path = Path("params_override") / f"{strategy_name}.json"
            ensure_dir(override_path.parent)
            with override_path.open("w", encoding="utf-8") as fh:
                json.dump(best_params, fh, indent=2)

        append_manifest(
            datetime.utcnow(),
            strategy_name,
            status="tuned",
            params_hash=hash_dict(best_params),
            timings={"trials": float(n_trials)},
            config=config,
        )

        return {
            "best_params": best_params,
            "best_mar": best_mar,
            "baseline_mar": baseline.get("mar", 0.0),
            "study": study.study_name,
        }


__all__ = ["OptunaTuner"]
