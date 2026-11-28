"""定时任务入口：同步富途港美股白名单历史 K 线与每手股数。"""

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

from futu_desk.data_sync import main

if __name__ == "__main__":
    raise SystemExit(main())
