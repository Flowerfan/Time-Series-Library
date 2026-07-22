#!/usr/bin/env python3
"""Prepare the DORIS satellite state-vector dataset for this repository.

The raw files contain one GCRS state vector per minute, with columns
``date X Y Z Vx Vy Vz``.  Position is measured in metres and velocity in
metres per second.  Each satellite is processed independently so neither
the split files nor downstream sliding windows cross satellite boundaries.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


DATE_COLUMN = "date"
FEATURE_COLUMNS = ["X", "Y", "Z", "Vx", "Vy", "Vz"]
COLUMNS = [DATE_COLUMN, *FEATURE_COLUMNS]
EXPECTED_INTERVAL = pd.Timedelta(minutes=1)
SATELLITE_ID_PATTERN = re.compile(r"_(\d+)\.txt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess the DORIS dataset")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dataset/doris_5yr"),
        help="Directory containing the per-satellite raw TXT directories",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <root>/processed)",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    return parser.parse_args()


def discover_raw_files(root: Path) -> list[Path]:
    files = sorted(root.glob("*/pv_interpolated_1min_*.txt"))
    if not files:
        raise FileNotFoundError(f"No DORIS raw files found below {root}")
    return files


def load_raw_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        parse_dates=[DATE_COLUMN],
        dtype={column: np.float64 for column in FEATURE_COLUMNS},
    )
    if frame.empty:
        raise ValueError(f"Raw file is empty: {path}")
    if frame[COLUMNS].isna().any().any():
        raise ValueError(f"Raw file contains missing or invalid values: {path}")
    if not frame[DATE_COLUMN].is_monotonic_increasing:
        raise ValueError(f"Timestamps are not sorted: {path}")
    if frame[DATE_COLUMN].duplicated().any():
        raise ValueError(f"Raw file contains duplicate timestamps: {path}")
    return frame


def continuous_segment_ids(dates: pd.Series) -> np.ndarray:
    starts = dates.diff().ne(EXPECTED_INTERVAL).to_numpy()
    starts[0] = True
    return np.cumsum(starts, dtype=np.int64) - 1


def choose_segment_splits(
    segment_sizes: np.ndarray, train_ratio: float, val_ratio: float
) -> tuple[int, int]:
    """Return segment-count cut points nearest the requested row ratios."""
    segment_count = len(segment_sizes)
    if segment_count < 3:
        raise ValueError(
            "At least three continuous segments are required to create "
            "non-empty train, validation, and test splits"
        )

    cumulative_rows = np.cumsum(segment_sizes)
    total_rows = int(cumulative_rows[-1])

    train_candidates = np.arange(1, segment_count - 1)
    train_cut = int(
        train_candidates[
            np.argmin(np.abs(cumulative_rows[train_candidates - 1] - train_ratio * total_rows))
        ]
    )

    val_end_ratio = train_ratio + val_ratio
    val_candidates = np.arange(train_cut + 1, segment_count)
    val_cut = int(
        val_candidates[
            np.argmin(np.abs(cumulative_rows[val_candidates - 1] - val_end_ratio * total_rows))
        ]
    )
    return train_cut, val_cut


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
        float_format="%.6f",
    )


def main() -> None:
    args = parse_args()
    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be between zero and one")
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be between zero and one")
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train and validation ratios must sum to less than one")

    root = args.root.resolve()
    output = (args.output or root / "processed").resolve()
    for directory in ("all", "train", "val", "test", "metadata"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    segment_records: list[dict[str, object]] = []
    satellite_records: list[dict[str, object]] = []
    train_sum = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
    train_sum_squares = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
    train_row_count = 0

    for source in discover_raw_files(root):
        satellite_name = source.parent.name
        match = SATELLITE_ID_PATTERN.search(source.name)
        if match is None:
            raise ValueError(f"Cannot determine satellite ID from {source.name}")
        satellite_id = match.group(1)
        output_name = f"{satellite_name}_{satellite_id}.csv"

        frame = load_raw_file(source)
        segment_ids = continuous_segment_ids(frame[DATE_COLUMN])
        segment_sizes = np.bincount(segment_ids)
        train_cut, val_cut = choose_segment_splits(
            segment_sizes, args.train_ratio, args.val_ratio
        )

        split_by_segment = np.full(len(segment_sizes), "test", dtype=object)
        split_by_segment[:train_cut] = "train"
        split_by_segment[train_cut:val_cut] = "val"
        row_splits = split_by_segment[segment_ids]

        write_csv(frame, output / "all" / output_name)
        split_counts: dict[str, int] = {}
        for split in ("train", "val", "test"):
            split_frame = frame.loc[row_splits == split, COLUMNS]
            if split_frame.empty:
                raise ValueError(f"{source} produced an empty {split} split")
            write_csv(split_frame, output / split / output_name)
            split_counts[split] = len(split_frame)

            if split == "train":
                values = split_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
                train_sum += values.sum(axis=0)
                train_sum_squares += np.square(values).sum(axis=0)
                train_row_count += len(values)

        segment_starts = np.flatnonzero(
            np.r_[True, segment_ids[1:] != segment_ids[:-1]]
        )
        segment_ends = np.r_[segment_starts[1:], len(frame)]
        for segment_id, (start, end) in enumerate(zip(segment_starts, segment_ends)):
            segment_records.append(
                {
                    "satellite": satellite_name,
                    "satellite_id": satellite_id,
                    "segment_id": segment_id,
                    "split": split_by_segment[segment_id],
                    "start_row": int(start),
                    "end_row_exclusive": int(end),
                    "rows": int(end - start),
                    "start_time": frame.iloc[start][DATE_COLUMN],
                    "end_time": frame.iloc[end - 1][DATE_COLUMN],
                    "source_file": str(source.relative_to(root)),
                    "csv_file": output_name,
                }
            )

        satellite_records.append(
            {
                "satellite": satellite_name,
                "satellite_id": satellite_id,
                "rows": len(frame),
                "segments": len(segment_sizes),
                "start_time": frame.iloc[0][DATE_COLUMN],
                "end_time": frame.iloc[-1][DATE_COLUMN],
                **{f"{split}_rows": count for split, count in split_counts.items()},
            }
        )

    train_mean = train_sum / train_row_count
    train_var = np.maximum(train_sum_squares / train_row_count - np.square(train_mean), 0)
    train_scale = np.sqrt(train_var)
    train_scale[train_scale == 0] = 1.0
    np.savez(
        output / "metadata" / "scaler.npz",
        mean=train_mean,
        var=train_var,
        scale=train_scale,
        n_samples_seen=np.asarray(train_row_count, dtype=np.int64),
        feature_columns=np.asarray(FEATURE_COLUMNS),
    )

    segments = pd.DataFrame(segment_records)
    satellites = pd.DataFrame(satellite_records)
    segments.to_csv(output / "metadata" / "segments.csv", index=False)
    satellites.to_csv(output / "metadata" / "satellites.csv", index=False)

    metadata = {
        "dataset": "doris_5yr",
        "coordinate_system": "GCRS",
        "coordinate_conversion": "ITRF to GCRS completed before preprocessing",
        "position_columns": ["X", "Y", "Z"],
        "position_unit": "m",
        "velocity_columns": ["Vx", "Vy", "Vz"],
        "velocity_unit": "m/s",
        "velocity_conversion": "dm/s to m/s completed before preprocessing",
        "sampling_interval": "1 minute",
        "continuous_segment_rule": "adjacent timestamps differ by exactly 1 minute",
        "split_strategy": "per satellite, chronological, nearest continuous-segment boundary",
        "split_ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": round(1 - args.train_ratio - args.val_ratio, 10),
        },
        "features": FEATURE_COLUMNS,
        "train_scaler": "StandardScaler fitted globally per feature on train rows only",
    }
    with (output / "metadata" / "dataset.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(satellites.to_string(index=False))
    print(f"\nWrote processed DORIS dataset to {output}")
    print(f"Continuous segments: {len(segments)}")
    print(f"Training rows used for scaling: {train_row_count}")


if __name__ == "__main__":
    main()
