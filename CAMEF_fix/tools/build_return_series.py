#!/usr/bin/env python3
"""Build leakage-safe OHLC return series for CAMEF.

Each output bar is expressed relative to the previous bar's close:

    return_X[t] = X[t] / Close[t-1] - 1

for X in Open, High, Low, Close.  The output deliberately keeps the original
OHLC column names so the released four-channel CAMEF dataloader can consume it
by changing only ``series_dir``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["date", "date_int", "Open", "High", "Low", "Close"]
VALUE_COLUMNS = ["Open", "High", "Low", "Close"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_price_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if list(raw.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Expected columns {REQUIRED_COLUMNS}, got {list(raw.columns)}"
        )
    if raw[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Input contains missing values")

    numeric = raw[VALUE_COLUMNS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Input OHLC contains non-finite values")

    work = raw.copy()
    work[VALUE_COLUMNS] = numeric
    before = len(work)
    work = work.drop_duplicates(keep="first").copy()
    exact_duplicates_removed = before - len(work)

    # This builder targets positive-valued market price/index OHLC series. A
    # non-positive bar cannot produce a meaningful relative return and is a
    # clear data-quality failure for INDU (the released file contains one such
    # corrupted bar with Low=0 and Close=19.34 amid ~15,000 index levels).
    nonpositive_mask = (work[VALUE_COLUMNS] <= 0).any(axis=1)
    nonpositive_rows = work.loc[
        nonpositive_mask, ["date", "date_int", *VALUE_COLUMNS]
    ].to_dict("records")
    work = work.loc[~nonpositive_mask].copy()

    # Stable sorting preserves source order for equal timestamps. Exact duplicate
    # rows have already been removed, so any remaining duplicate timestamp is a
    # real conflict and must be resolved explicitly rather than silently chosen.
    work = work.sort_values("date_int", kind="stable").reset_index(drop=True)
    conflicting_timestamps = int(work["date_int"].duplicated(keep=False).sum())
    if conflicting_timestamps:
        raise ValueError(
            f"Found {conflicting_timestamps} rows with conflicting duplicate timestamps"
        )

    stats = {
        "input_rows": before,
        "exact_duplicate_rows_removed": exact_duplicates_removed,
        "nonpositive_ohlc_rows_removed": len(nonpositive_rows),
        "removed_nonpositive_ohlc_rows": nonpositive_rows,
        "clean_price_rows": len(work),
    }
    return work, stats


def build_return_frame(clean_prices: pd.DataFrame) -> pd.DataFrame:
    previous_close = clean_prices["Close"].shift(1)
    invalid_denominator = previous_close.notna() & (previous_close <= 0)
    if invalid_denominator.any():
        examples = clean_prices.loc[
            invalid_denominator, ["date", "date_int"]
        ].head().to_dict("records")
        raise ValueError(
            "Previous Close must be positive for simple returns; "
            f"invalid rows include {examples}"
        )

    result = clean_prices[["date", "date_int"]].copy()
    result[VALUE_COLUMNS] = clean_prices[VALUE_COLUMNS].div(previous_close, axis=0).sub(1.0)
    result = result.iloc[1:].reset_index(drop=True)

    values = result[VALUE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise AssertionError("Generated return series contains non-finite values")
    if not result["date_int"].is_monotonic_increasing:
        raise AssertionError("Generated return timestamps are not monotonic")
    if result["date_int"].duplicated().any():
        raise AssertionError("Generated return timestamps are not unique")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("dataset/time-sersseries/INDU.csv"),
        help="Source OHLC CSV (default: INDU price series).",
    )
    parser.add_argument(
        "--clean-output-dir",
        type=Path,
        default=Path("dataset/time-sersseries-clean"),
        help="Destination directory for the cleaned price-level CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/time-sersseries-returns"),
        help="Destination directory; source basename is preserved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    clean_output_dir = args.clean_output_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    raw = pd.read_csv(input_path)
    clean_prices, cleaning_stats = clean_price_frame(raw)

    clean_output_dir.mkdir(parents=True, exist_ok=True)
    clean_output_path = clean_output_dir / input_path.name
    clean_prices.to_csv(clean_output_path, index=False, float_format="%.12g")

    clean_roundtrip = pd.read_csv(clean_output_path)
    if list(clean_roundtrip.columns) != REQUIRED_COLUMNS or len(clean_roundtrip) != len(clean_prices):
        raise AssertionError("Serialized clean price CSV failed schema/row-count check")
    if not clean_roundtrip["date_int"].is_monotonic_increasing:
        raise AssertionError("Serialized clean price timestamps are not monotonic")
    if clean_roundtrip["date_int"].duplicated().any():
        raise AssertionError("Serialized clean price timestamps are not unique")

    result = build_return_frame(clean_roundtrip)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / input_path.name
    result.to_csv(output_path, index=False, float_format="%.12g")

    # Verify the serialized artifact, not only the in-memory dataframe.
    roundtrip = pd.read_csv(output_path)
    if list(roundtrip.columns) != REQUIRED_COLUMNS or len(roundtrip) != len(result):
        raise AssertionError("Serialized return CSV failed schema/row-count check")
    if not np.isfinite(roundtrip[VALUE_COLUMNS].to_numpy(dtype=np.float64)).all():
        raise AssertionError("Serialized return CSV contains non-finite values")

    manifest = {
        "schema_version": 1,
        "series_id": input_path.stem,
        "transformation": "simple OHLC returns relative to previous Close",
        "formula": "return_X[t] = X[t] / Close[t-1] - 1 for X in Open, High, Low, Close",
        "duplicate_policy": "remove exact duplicate rows; reject conflicting duplicate timestamps",
        "invalid_price_policy": "remove rows with any non-positive OHLC value",
        "first_row_policy": "drop because Close[t-1] is unavailable",
        "overnight_policy": "retain return across consecutive observed bars, including session gaps",
        "input_path": str(args.input),
        "clean_price_path": str(args.clean_output_dir / input_path.name),
        "output_path": str(args.output_dir / input_path.name),
        "input_sha256": sha256_file(input_path),
        "clean_price_sha256": sha256_file(clean_output_path),
        "output_sha256": sha256_file(output_path),
        **cleaning_stats,
        "rows_without_previous_close_removed": 1,
        "output_rows": len(result),
        "first_timestamp": str(result.iloc[0]["date"]),
        "last_timestamp": str(result.iloc[-1]["date"]),
        "return_summary": {
            column: {
                "min": float(result[column].min()),
                "max": float(result[column].max()),
                "mean": float(result[column].mean()),
                "std": float(result[column].std(ddof=1)),
            }
            for column in VALUE_COLUMNS
        },
    }
    manifest_path = output_dir / f"{input_path.stem}_return_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
