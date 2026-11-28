"""System One experiments. Importing `s1` puts foundation/ on sys.path, so the copied packages
`sim`, `sched`, `worldmodel` and `pis` import as they did in the original project."""
from __future__ import annotations

import sys
from pathlib import Path

FOUNDATION = Path(__file__).resolve().parent.parent / "foundation"

if str(FOUNDATION) not in sys.path:
    sys.path.insert(0, str(FOUNDATION))
