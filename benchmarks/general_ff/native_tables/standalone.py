"""Launch the offline 26A table exporter from the standalone directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "src"
    sys.path[:0] = [str(root), str(root / "amoeba"), str(root / "penetration")]
    for flag in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(flag, "1")
    from native_tables.export import main

    main()
