#!/usr/bin/env python3
"""Convert extracted voice-line metadata to Qwen3-TTS JSONL."""

import argparse
import csv
import json
from pathlib import Path


def prepare(dataset: Path, reference: Path, output: Path) -> int:
    dataset = dataset.resolve(strict=True)
    reference = reference.resolve(strict=True)
    if not reference.is_file():
        raise ValueError(f"Reference audio is not a file: {reference}")
    rows = []
    with (dataset / "metadata.csv").open(encoding="utf-8", newline="") as metadata:
        for line, row in enumerate(csv.reader(metadata, delimiter="|"), 1):
            if len(row) != 2 or not row[1].strip():
                raise ValueError(f"Invalid metadata row {line}")
            audio = (dataset / row[0]).resolve(strict=True)
            if not audio.is_relative_to(dataset) or not audio.is_file():
                raise ValueError(f"Invalid audio path at row {line}")
            rows.append({"audio": str(audio), "text": row[1], "ref_audio": str(reference)})
    if not rows:
        raise ValueError("Dataset is empty")
    with output.open("x", encoding="utf-8") as manifest:
        for row in rows:
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Prepared {prepare(args.dataset, args.reference, args.output)} samples")


if __name__ == "__main__":
    main()
