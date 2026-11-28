"""定时任务入口：盘中定时计算已放行策略信号、过风控墙并执行（默认 dry-run）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)
os.chdir(ROOT)

from exec.futu_sim import main

if __name__ == "__main__":
    raise SystemExit(main())
