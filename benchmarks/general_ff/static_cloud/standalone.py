"""Start the offline static charge and penetration table compiler from the extracted directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    src = Path(__file__).resolve().parent / "src"
    sys.path[:0] = [str(src), str(src / "amoeba"), str(src / "penetration")]
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    from static_cloud.export import main

    main()
