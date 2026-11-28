"""定时任务入口：盘前核对 OpenD 行情连通性、K 线额度与白名单模拟盘账户。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)
os.chdir(ROOT)

from exec.futu_sim import DEFAULT_APPROVED_PATH, premarket_check


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="盘前自检：OpenD、额度与模拟盘账户状态")
    parser.add_argument("--approved", default=str(DEFAULT_APPROVED_PATH), help="人工放行策略 JSON 路径")
    args = parser.parse_args(argv)
    try:
        report = premarket_check(approved_path=args.approved)
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"盘前自检失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
