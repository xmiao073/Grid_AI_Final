"""CLI for the archived obstacle-pair builder; run from any directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.obstacle_pairs_v5 import main

if __name__ == "__main__":
    main()
