import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.data import assign_splits, read_records, write_manifests


def main():
    parser = argparse.ArgumentParser(description="Validate CSV and create patient-disjoint manifests")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = assign_splits(read_records(args.csv, args.image_root), args.seed)
    print(json.dumps(write_manifests(rows, args.out), indent=2))


if __name__ == "__main__":
    main()
