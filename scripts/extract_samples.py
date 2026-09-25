"""Build the sample file consumed by training and evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataio import extract_record, read_jsonl, write_jsonl  # noqa: E402


def extract(input_path: Path, output_path: Path) -> None:
    samples = [extract_record(record) for record in read_jsonl(input_path)]
    write_jsonl(output_path, samples)
    train_count = sum(record["split"] == "train" for record in samples)
    test_count = sum(record["split"] == "test" for record in samples)
    print(f"wrote {len(samples)} samples to {output_path}  train={train_count}  test={test_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract selector samples from raw JSONL.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "example.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "samples.jsonl")
    args = parser.parse_args()
    extract(args.input, args.output)


if __name__ == "__main__":
    main()
