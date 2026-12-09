"""
Strategy file I/O — load, save, list strategies and results.
Extracted from src/ui/strategy_page.py.
"""

import os
import json
import glob
from datetime import datetime

from src.shared.constants.paths import STRATEGY_DIR, RESULTS_DIR

os.makedirs(STRATEGY_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def list_strategies() -> list:
    """Return sorted list of strategy file paths."""
    return sorted(glob.glob(f"{STRATEGY_DIR}/*.json"), reverse=True)


def load_strategy(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_strategy(name: str, strategy_def: dict) -> str:
    safe_name = name.replace(" ", "_").replace("/", "_")
    path = f"{STRATEGY_DIR}/{safe_name}.json"
    strategy_def["name"] = name
    strategy_def["saved_at"] = datetime.now().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strategy_def, f, indent=2, ensure_ascii=False)
    return path


def save_result(strategy_name: str, ticker: str, period: str, metrics: dict):
    safe = strategy_name.replace(" ", "_").replace("/", "_")
    path = f"{RESULTS_DIR}/{safe}_{ticker}_{period}.json"
    payload = {
        "strategy": strategy_name,
        "ticker": ticker,
        "period": period,
        "saved_at": datetime.now().isoformat(),
        "metrics": metrics
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def list_results() -> list:
    return sorted(glob.glob(f"{RESULTS_DIR}/*.json"), reverse=True)


def list_strategies_with_defs() -> list:
    """Return list of dicts with name, def, path for strategy comparison page."""
    strategies = []
    for f in glob.glob(f"{STRATEGY_DIR}/*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
                strategies.append({
                    "name": data.get("name", os.path.basename(f)),
                    "def": data,
                    "path": f
                })
        except Exception:
            continue
    return sorted(strategies, key=lambda x: x["name"])
