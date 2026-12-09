"""Compatibility imports for archived training scripts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.obstacle_pair_inputs import ROOT, case, digest, load_training
