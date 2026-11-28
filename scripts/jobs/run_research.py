"""定时任务入口：对本地同步的港美股 K 线目录运行一轮七道关卡研究。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)
os.chdir(ROOT)

from neon_desk.cli import main as neon_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对指定市场与周期的本地 K 线目录运行研究台")
    parser.add_argument("--market", default="US", choices=("US", "HK"), help="市场代码：US 或 HK")
    parser.add_argument("--timeframe", default="60m", choices=("1d", "60m", "15m", "5m"), help="K 线周期")
    parser.add_argument("--bars-root", default="data/bars", help="K 线根目录，默认 data/bars")
    parser.add_argument("--out", default="runs", help="研究报告输出目录")
    parser.add_argument("--jobs", type=int, default=4, help="并行进程数")
    parser.add_argument("--seed", type=int, default=7, help="随机种子")
    args = parser.parse_args(argv)

    csv_dir = Path(args.bars_root) / args.market / args.timeframe
    cli_args = [
        "run",
        "--csv-dir",
        str(csv_dir),
        "--market",
        args.market,
        "--timeframe",
        args.timeframe,
        "--out",
        args.out,
        "--jobs",
        str(args.jobs),
        "--seed",
        str(args.seed),
    ]
    return neon_main(cli_args)


if __name__ == "__main__":
    raise SystemExit(main())
