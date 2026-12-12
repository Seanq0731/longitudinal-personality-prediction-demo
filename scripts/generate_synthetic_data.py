"""Generate fictional longitudinal measurements locally."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import AblationError, SEED
from src.synthetic import generate_synthetic

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/synthetic")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        folder = generate_synthetic(args.output_dir, seed=args.seed)
    except AblationError as error:
        raise SystemExit(str(error)) from None
    print(f"Created fictional measurements and outcomes in {folder}")
