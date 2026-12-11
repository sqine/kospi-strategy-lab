"""
Check every stored OHLCV file and write a data-quality report.

Usage (from the project root):
    python scripts/validate_data.py            # all files in data/ohlcv
    python scripts/validate_data.py 005930     # selected tickers
Output: data/quality/ohlcv_issues.csv (not committed) and a summary on screen.
"""

import glob
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.data_pipeline.validate import check_file, summarize  # noqa: E402


def main(symbols):
    calendar = None
    if os.path.exists("data/macro/KOSPI.parquet"):
        calendar = pd.to_datetime(pd.read_parquet("data/macro/KOSPI.parquet").index)
    paths = [f"data/ohlcv/{s}.parquet" for s in symbols] if symbols else sorted(glob.glob("data/ohlcv/*.parquet"))
    report = summarize({Path(p).stem: check_file(p, calendar) for p in paths if os.path.exists(p)})
    os.makedirs("data/quality", exist_ok=True)
    report.to_csv("data/quality/ohlcv_issues.csv", index=False)
    print(f"{len(paths)} files checked, calendar: {'KOSPI index' if calendar is not None else 'none'}")
    if report.empty:
        print("no issues")
        return
    print(report.groupby(["level", "check"])["symbol"].nunique().rename("files").to_string())
    errors = report[report["level"] == "error"]
    if not errors.empty:
        print("\nerrors:")
        print(errors[["symbol", "check", "count", "dates"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
