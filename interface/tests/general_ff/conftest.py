"""Resolve the standalone experiment scripts from the checkout or extracted bundle."""

import sys
from pathlib import Path


def pytest_configure(config):
    root = Path(__file__).resolve().parents[3]
    scripts = root / "benchmarks/general_ff"
    if not (scripts / "permanent.py").is_file():
        scripts = root / "src"
    if not (scripts / "permanent.py").is_file():
        raise FileNotFoundError("Missing general_ff experiment sources")
    entry = str(scripts)
    if entry not in sys.path:
        sys.path.insert(0, entry)
        config.add_cleanup(lambda: sys.path.remove(entry))
