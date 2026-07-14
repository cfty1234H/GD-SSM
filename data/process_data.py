"""Build the processed traffic datasets used by the GD-SSM experiments.

The script does not download or redistribute third-party benchmark data. Place
the four expected raw files under ``data/raw`` (or pass ``--raw-dir``), then run
this file to create the NPZ files consumed by the experiment notebooks.

Processing contract
-------------------
* use the dataset's training split to compute one global mean and standard
  deviation for the traffic channel (60% for PeMS04/PeMS08 and 70% for
  METR-LA/PEMS-BAY);
* normalize the traffic channel with those statistics;
* append a 5-minute time-of-day index in [0, 287] and a day-of-week index in
  [0, 6];
* save ``data``, ``mean``, and ``std`` in each compressed NPZ file.

The normalization window matches the training split used by each experiment
notebook, so validation and test observations never contribute to the
normalization statistics.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
SAMPLE_INTERVAL_MINUTES = 5


@dataclass(frozen=True)
class DatasetSpec:
    """Input and output contract for one benchmark dataset."""

    name: str
    input_kind: str
    raw_filename: str
    output_filename: str
    expected_time_steps: int
    expected_nodes: int
    train_fraction: float
    start_time: str | None = None


DATASETS: dict[str, DatasetSpec] = {
    "pems04": DatasetSpec(
        name="pems04",
        input_kind="pems_npz",
        raw_filename="PEMS04.npz",
        output_filename="pems04_processed.npz",
        expected_time_steps=16_992,
        expected_nodes=307,
        train_fraction=0.60,
        start_time="2018-01-01 00:00:00",
    ),
    "pems08": DatasetSpec(
        name="pems08",
        input_kind="pems_npz",
        raw_filename="PEMS08.npz",
        output_filename="pems08_processed.npz",
        expected_time_steps=17_856,
        expected_nodes=170,
        train_fraction=0.60,
        start_time="2016-07-01 00:00:00",
    ),
    "metr-la": DatasetSpec(
        name="metr-la",
        input_kind="timestamped_csv",
        raw_filename="vel_metr_la.csv",
        output_filename="metr-la_processed.npz",
        expected_time_steps=34_272,
        expected_nodes=207,
        train_fraction=0.70,
    ),
    "pems-bay": DatasetSpec(
        name="pems-bay",
        input_kind="timestamped_csv",
        raw_filename="vel_pems_bay.csv",
        output_filename="pems-bay_processed.npz",
        expected_time_steps=52_116,
        expected_nodes=325,
        train_fraction=0.70,
    ),
}


def load_pems_npz(path: Path, spec: DatasetSpec) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Load the flow channel from a PeMS NPZ file and construct timestamps."""

    with np.load(path, allow_pickle=False) as archive:
        if "data" not in archive.files:
            raise KeyError(f"{path} does not contain the required 'data' array")
        raw = np.asarray(archive["data"])

    if raw.ndim != 3 or raw.shape[2] < 1:
        raise ValueError(
            f"{path} must have shape [time, node, feature]; found {raw.shape}"
        )
    if spec.start_time is None:
        raise ValueError(f"No start time is configured for {spec.name}")

    values = raw[..., 0]
    timestamps = pd.date_range(
        start=spec.start_time,
        periods=values.shape[0],
        freq=f"{SAMPLE_INTERVAL_MINUTES}min",
    )
    return values, timestamps


def load_timestamped_csv(
    path: Path, spec: DatasetSpec
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Load timestamps and node speeds from the METR-LA/PEMS-BAY CSV format."""

    frame = pd.read_csv(path, parse_dates=[0])
    if frame.shape[1] < 2:
        raise ValueError(
            f"{path} must contain one timestamp column and at least one node column"
        )

    timestamps = pd.DatetimeIndex(frame.iloc[:, 0])
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
    return values, timestamps


def validate_input(
    values: np.ndarray, timestamps: pd.DatetimeIndex, spec: DatasetSpec
) -> None:
    """Reject a raw file that is inconsistent with the paper's data version."""

    expected_shape = (spec.expected_time_steps, spec.expected_nodes)
    if values.shape != expected_shape:
        raise ValueError(
            f"{spec.name} has shape {values.shape}; expected {expected_shape}. "
            "Check that the documented benchmark version is being used."
        )
    if len(timestamps) != spec.expected_time_steps:
        raise ValueError(
            f"{spec.name} has {len(timestamps)} timestamps; "
            f"expected {spec.expected_time_steps}"
        )
    if timestamps.hasnans:
        raise ValueError(f"{spec.name} contains an invalid timestamp")
    if not np.isfinite(values).all():
        raise ValueError(f"{spec.name} contains NaN or infinite traffic values")

    expected_delta = pd.Timedelta(minutes=SAMPLE_INTERVAL_MINUTES)
    deltas = timestamps[1:] - timestamps[:-1]
    if not (deltas > pd.Timedelta(0)).all():
        raise ValueError(
            f"{spec.name} timestamps must be strictly increasing"
        )
    if not ((deltas / expected_delta) % 1 == 0).all():
        raise ValueError(
            f"{spec.name} contains a timestamp interval that is not a multiple "
            f"of {SAMPLE_INTERVAL_MINUTES} minutes"
        )

    gap_count = int((deltas != expected_delta).sum())
    if gap_count:
        print(
            f"[{spec.name}] note: {gap_count} timestamp gap(s) exceed "
            f"{SAMPLE_INTERVAL_MINUTES} minutes; calendar features retain the "
            "timestamps recorded in the source file"
        )


def build_processed_array(
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    normalization_fraction: float,
) -> tuple[np.ndarray, np.generic, np.generic]:
    """Normalize traffic values and append time-of-day/day-of-week channels."""

    if not 0.0 < normalization_fraction < 1.0:
        raise ValueError(
            "normalization_fraction must be strictly between 0 and 1; "
            f"found {normalization_fraction}"
        )

    normalization_end = int(values.shape[0] * normalization_fraction)
    reference_values = values[:normalization_end]
    mean = np.mean(reference_values)
    std = np.std(reference_values)

    if not np.isfinite(mean) or not np.isfinite(std) or float(std) <= 0:
        raise ValueError(f"Invalid normalization statistics: mean={mean}, std={std}")

    normalized = (values - mean) / std
    time_of_day = (
        (timestamps.hour * 60 + timestamps.minute) // SAMPLE_INTERVAL_MINUTES
    ).to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()

    # The published arrays are float64 after combining the floating-point
    # traffic channel with integer calendar channels.
    processed = np.empty((*values.shape, 3), dtype=np.float64)
    processed[..., 0] = normalized
    processed[..., 1] = time_of_day[:, None]
    processed[..., 2] = day_of_week[:, None]
    return processed, mean, std


def save_processed_npz(
    path: Path, data: np.ndarray, mean: np.generic, std: np.generic, overwrite: bool
) -> None:
    """Write an NPZ atomically so an interrupted run cannot leave a partial file."""

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists; pass --overwrite to replace it"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("wb") as handle:
            np.savez_compressed(handle, data=data, mean=mean, std=std)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def processed_content_sha256(
    data: np.ndarray, mean: np.generic, std: np.generic
) -> str:
    """Hash array contents independently of ZIP metadata and operating system.

    An NPZ file is a ZIP archive. Two archives can contain byte-identical NumPy
    arrays while their file-level hashes differ because ZIP metadata records the
    creating platform. This canonical digest includes each array's name, dtype,
    shape, and C-order bytes, so it is suitable for cross-platform verification.
    """

    digest = hashlib.sha256()
    digest.update(b"GDSSM-PROCESSED-CONTENT-V1\0")
    for name, value in (("data", data), ("mean", mean), ("std", std)):
        array = np.asarray(value)
        digest.update(name.encode("ascii") + b"\0")
        digest.update(array.dtype.str.encode("ascii") + b"\0")
        shape = ",".join(str(dimension) for dimension in array.shape)
        digest.update(shape.encode("ascii") + b"\0")

        contiguous = np.ascontiguousarray(array)
        byte_view = memoryview(contiguous).cast("B")
        for offset in range(0, len(byte_view), 1024 * 1024):
            digest.update(byte_view[offset : offset + 1024 * 1024])
    return digest.hexdigest()


def read_checksum_manifest(path: Path) -> dict[str, str]:
    """Read a standard ``sha256sum``-style manifest."""

    checksums: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed checksum line {line_number} in {path}")
        digest, filename = fields
        filename = filename.lstrip("*")
        if len(digest) != 64:
            raise ValueError(f"Invalid SHA-256 value on line {line_number} in {path}")
        checksums[filename] = digest.lower()
    return checksums


def process_dataset(
    spec: DatasetSpec, raw_dir: Path, output_dir: Path, overwrite: bool
) -> tuple[Path, str]:
    """Process one dataset according to its declared input contract."""

    input_path = raw_dir / spec.raw_filename
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Missing raw file for {spec.name}: {input_path}"
        )

    print(f"[{spec.name}] input:  {input_path}")
    if spec.input_kind == "pems_npz":
        values, timestamps = load_pems_npz(input_path, spec)
    elif spec.input_kind == "timestamped_csv":
        values, timestamps = load_timestamped_csv(input_path, spec)
    else:
        raise ValueError(f"Unsupported input kind: {spec.input_kind}")

    validate_input(values, timestamps, spec)
    processed, mean, std = build_processed_array(
        values,
        timestamps,
        normalization_fraction=spec.train_fraction,
    )
    content_digest = processed_content_sha256(processed, mean, std)
    output_path = output_dir / spec.output_filename
    save_processed_npz(output_path, processed, mean, std, overwrite=overwrite)

    print(f"[{spec.name}] shape:  {processed.shape}")
    print(f"[{spec.name}] normalization fraction: {spec.train_fraction:.0%}")
    print(f"[{spec.name}] mean:   {float(mean):.10f}")
    print(f"[{spec.name}] std:    {float(std):.10f}")
    print(f"[{spec.name}] output: {output_path}")
    return output_path, content_digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the processed NPZ files used by GD-SSM."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=SCRIPT_DIR / "raw",
        help="directory containing the four documented raw files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="directory for the processed NPZ files (default: data/)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASETS),
        default=list(DATASETS),
        help="datasets to process (default: all four)",
    )
    parser.add_argument(
        "--content-checksums",
        type=Path,
        default=SCRIPT_DIR / "content_checksums.sha256",
        help="expected cross-platform array-content checksum manifest",
    )
    parser.add_argument(
        "--skip-content-verification",
        action="store_true",
        help="create files without comparing their arrays with the published manifest",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace processed files that already exist",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_names = list(dict.fromkeys(args.datasets))

    expected_checksums: dict[str, str] = {}
    if not args.skip_content_verification:
        if not args.content_checksums.is_file():
            raise FileNotFoundError(
                f"Content-checksum manifest not found: {args.content_checksums}. "
                "Use --skip-content-verification only for a deliberate data variant."
            )
        expected_checksums = read_checksum_manifest(args.content_checksums)

    mismatches: list[str] = []
    for name in selected_names:
        output_path, content_digest = process_dataset(
            DATASETS[name],
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        print(f"[{name}] content sha256: {content_digest}")
        print(f"[{name}] file sha256:    {file_sha256(output_path)}")

        if expected_checksums:
            expected_digest = expected_checksums.get(output_path.name)
            if expected_digest is None:
                mismatches.append(f"{output_path.name}: missing from checksum manifest")
            elif content_digest != expected_digest:
                mismatches.append(
                    f"{output_path.name}: expected {expected_digest}, got {content_digest}"
                )
            else:
                print(f"[{name}] array content verified")

    if mismatches:
        details = "\n".join(f"- {item}" for item in mismatches)
        raise RuntimeError(f"Checksum verification failed:\n{details}")


if __name__ == "__main__":
    main()
