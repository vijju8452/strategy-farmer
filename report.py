"""Reporting utilities for simulation outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def build_reports(results_dir: str = "results") -> Dict[str, Path]:
    base = Path(results_dir)
    league_path = base / "league_table.csv"
    if not league_path.exists():
        raise FileNotFoundError("league_table.csv not found. Run simulations first.")
    league = pd.read_csv(league_path)
    html_path = base / "league_table.html"
    json_path = base / "league_table.json"
    league.to_html(html_path, index=False, float_format=lambda x: f"{x:.2f}")
    league.to_json(json_path, orient="records")
    summary = {
        "html": html_path,
        "json": json_path,
        "csv": league_path,
    }
    return summary


if __name__ == "__main__":
    paths = build_reports()
    print("Generated:")
    for kind, path in paths.items():
        print(f"  {kind}: {path}")
