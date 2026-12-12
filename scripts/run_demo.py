"""Run the local five-model synthetic ablation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cli import main
from src.settings import AblationError

if __name__ == "__main__":
    try:
        main()
    except (AblationError, OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
