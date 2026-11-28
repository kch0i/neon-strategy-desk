"""富途历史 K 线与基础信息同步模块。

通过本地 FutuOpenD 拉取白名单港美股正股/ETF 的前复权历史 K 线（支持增量落盘）
以及每手股数（lot_size）元数据。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from futu import RET_OK, AuType, KLType, Market as FutuMarket, OpenQuoteContext, SecurityType

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIVERSE_PATH = REPO_ROOT / "config" / "universe.json"
DEFAULT_BARS_ROOT = REPO_ROOT / "data" / "bars"
DEFAULT_LOT_SIZES_PATH = REPO_ROOT / "data" / "meta" / "lot_sizes.json"

TIMEFRAME_TO_KLTYPE = {
    "1d": KLType.K_DAY,
    "60m": KLType.K_60M,
    "15m": KLType.K_15M,
    "5m": KLType.K_5M,
}

DEFAULT_LOOKBACK_DAYS = {
    "1d": 730,
    "60m": 180,
    "15m": 60,
    "5m": 30,
}


def opend_address() -> tuple[str, int]:
    """读取环境变量中的 FutuOpenD 地址与端口。"""
    host = os.environ.get("FUTU_OPEND_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.environ.get("FUTU_OPEND_PORT", "11111").strip() or "11111"
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"FUTU_OPEND_PORT 必须是整数，当前为 {raw_port!r}") from exc
    return host, port


def load_universe(path: str | Path = DEFAULT_UNIVERSE_PATH) -> dict[str, Any]:
    """加载白名单标的池与市场配置 JSON。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到标的池配置文件: {file_path}")
    return json.loads(file_path.read_text(encoding="utf-8"))


def _symbol_market_map(universe: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for market_code, cfg in universe.get("markets", {}).items():
        for sym in cfg.get("symbols", []):
            mapping[sym] = market_code
    return mapping


def _format_bar_date(raw_time_key: str, timeframe: str) -> str:
    text = str(raw_time_key).strip()
    if timeframe == "1d":
        return text[:10]
    return text[:19]


def _read_existing_bars(csv_path: Path) -> dict[str, dict[str, str]]:
    if not csv_path.is_file():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row.get("date") or "").strip()
            if key:
                rows[key] = {
                    "date": key,
                    "open": str(row.get("open", "")),
                    "high": str(row.get("high", "")),
                    "low": str(row.get("low", "")),
                    "close": str(row.get("close", "")),
                    "volume": str(row.get("volume", "")),
                }
    return rows


def _write_bars_atomic(csv_path: Path, rows: dict[str, dict[str, str]]) -> int:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [rows[key] for key in sorted(rows)]
    tmp_path = csv_path.with_name(f"{csv_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["date", "open", "high", "low", "close", "volume"]
            )
            writer.writeheader()
            writer.writerows(ordered)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    tmp_path.replace(csv_path)
    return len(ordered)


def _validate_fetched_bars(
    symbol: str,
    timeframe: str,
    fetched: dict[str, dict[str, str]],
    existing: dict[str, dict[str, str]],
) -> None:
    """校验完整重拉后的前复权 K 线：非空、价格有限正数、覆盖范围未缩水。"""
    if not fetched:
        raise RuntimeError(f"{symbol} ({timeframe}) 未获取到任何 K 线数据，保留旧文件")
    for dt_key, row in fetched.items():
        for col in ("open", "high", "low", "close"):
            val = float(row[col])
            if not math.isfinite(val) or val <= 0:
                raise RuntimeError(f"{symbol} ({timeframe}) {dt_key} 的 {col}={val!r} 非有限正数")
        vol = int(row["volume"])
        if vol < 0:
            raise RuntimeError(f"{symbol} ({timeframe}) {dt_key} 的 volume={vol} 为负数")
    if existing:
        old_min, old_max = min(existing.keys()), max(existing.keys())
        new_min, new_max = min(fetched.keys()), max(fetched.keys())
        if new_min > old_min or new_max < old_max:
            raise RuntimeError(
                f"{symbol} ({timeframe}) 覆盖范围缩水：旧 [{old_min}, {old_max}]，新 [{new_min}, {new_max}]，保留旧文件"
            )


def check_kl_quota(quote_ctx: OpenQuoteContext, target_symbols: list[str]) -> dict[str, Any]:
    """检查历史 K 线额度，若剩余额度不足以覆盖未拉取过的新标的则显式报错。"""
    ret, data = quote_ctx.get_history_kl_quota(get_detail=True)
    if ret != RET_OK:
        raise RuntimeError(f"查询历史 K 线额度失败: {data}")
    if isinstance(data, (tuple, list)) and len(data) >= 3:
        used_quota = int(data[0])
        remain = int(data[1])
        detail_list = data[2] or []
    elif isinstance(data, dict):
        used_quota = int(data.get("used_quota", 0))
        remain = int(data.get("remain_quota", 0))
        detail_list = data.get("detail_list", []) or []
    else:
        raise RuntimeError(f"历史 K 线额度返回格式异常: {type(data)!r}")
    used_codes = {
        str(item.get("code", "")).strip()
        for item in detail_list
        if isinstance(item, dict)
    }
    new_symbols = [sym for sym in target_symbols if sym not in used_codes]
    if len(new_symbols) > remain:
        raise RuntimeError(
            f"历史 K 线额度不足：需要新增 {len(new_symbols)} 只 ({new_symbols})，剩余额度仅 {remain}"
        )
    return {"used_quota": used_quota, "remain_quota": remain, "detail_list": detail_list}


def fetch_kline_rows(
    quote_ctx: OpenQuoteContext,
    symbol: str,
    timeframe: str,
    *,
    start: str,
    end: str,
    sleep_sec: float = 0.55,
) -> dict[str, dict[str, str]]:
    """分页拉取单只标的的前复权历史 K 线，返回按时间字符串索引的行字典。"""
    if timeframe not in TIMEFRAME_TO_KLTYPE:
        raise ValueError(f"不支持的周期 {timeframe!r}")
    kl_type = TIMEFRAME_TO_KLTYPE[timeframe]
    collected: dict[str, dict[str, str]] = {}
    page_req_key = None
    while True:
        ret, df, next_key = quote_ctx.request_history_kline(
            symbol,
            start=start,
            end=end,
            ktype=kl_type,
            autype=AuType.QFQ,
            max_count=1000,
            page_req_key=page_req_key,
        )
        if ret != RET_OK:
            raise RuntimeError(f"拉取 {symbol} ({timeframe}) 历史 K 线失败: {df}")
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                dt_str = _format_bar_date(str(row["time_key"]), timeframe)
                collected[dt_str] = {
                    "date": dt_str,
                    "open": f"{float(row['open']):.6f}",
                    "high": f"{float(row['high']):.6f}",
                    "low": f"{float(row['low']):.6f}",
                    "close": f"{float(row['close']):.6f}",
                    "volume": str(int(float(row["volume"]))),
                }
        if next_key is None:
            break
        page_req_key = next_key
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    return collected


def sync_lot_sizes(
    quote_ctx: OpenQuoteContext,
    symbols_by_market: dict[str, list[str]],
    output_path: str | Path = DEFAULT_LOT_SIZES_PATH,
) -> dict[str, int]:
    """拉取白名单标的的每手股数（lot_size），合并写入本地 JSON 缓存。"""
    out_file = Path(output_path)
    lot_sizes: dict[str, int] = {}
    if out_file.is_file():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            lot_sizes.update({str(k): int(v) for k, v in existing.items()})

    market_enum = {"US": FutuMarket.US, "HK": FutuMarket.HK}
    for market_code, codes in symbols_by_market.items():
        if not codes:
            continue
        futu_mkt = market_enum[market_code]
        for sec_type in (SecurityType.STOCK, SecurityType.ETF):
            ret, df = quote_ctx.get_stock_basicinfo(futu_mkt, stock_type=sec_type, code_list=codes)
            if ret != RET_OK:
                raise RuntimeError(f"获取 {market_code} ({sec_type}) 基础信息失败: {df}")
            if df is not None and not df.empty:
                for _, row in df.iterrows():
                    code = str(row["code"]).strip()
                    lot = int(row["lot_size"])
                    if code and lot > 0:
                        lot_sizes[code] = lot

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_name(f"{out_file.name}.{os.getpid()}.tmp")
    tmp_file.write_text(json.dumps(lot_sizes, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp_file.replace(out_file)
    return lot_sizes


def sync_bars(
    *,
    market: str = "ALL",
    symbols: list[str] | None = None,
    timeframes: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    universe_path: str | Path = DEFAULT_UNIVERSE_PATH,
    bars_root: str | Path = DEFAULT_BARS_ROOT,
    lot_sizes_path: str | Path = DEFAULT_LOT_SIZES_PATH,
    include_lot_sizes: bool = True,
    sleep_sec: float = 0.55,
) -> dict[str, Any]:
    """同步白名单港美股历史 K 线与 lot_size 到本地目录，返回同步摘要。"""
    universe = load_universe(universe_path)
    sym_to_mkt = _symbol_market_map(universe)
    mkt_filter = market.strip().upper()

    if symbols:
        target_symbols = [s.strip() for s in symbols if s.strip()]
        unknown = [s for s in target_symbols if s not in sym_to_mkt]
        if unknown:
            raise ValueError(f"存在非白名单标的: {unknown}")
        if mkt_filter != "ALL":
            target_symbols = [s for s in target_symbols if sym_to_mkt[s] == mkt_filter]
    else:
        if mkt_filter == "ALL":
            target_symbols = list(sym_to_mkt.keys())
        elif mkt_filter in universe.get("markets", {}):
            target_symbols = list(universe["markets"][mkt_filter]["symbols"])
        else:
            raise ValueError(f"不支持的市场过滤 {market!r}，可选 US / HK / ALL")

    if not target_symbols:
        raise ValueError("没有需要同步的白名单标的")

    tf_list = timeframes or [universe.get("default_timeframe", "60m")]
    for tf in tf_list:
        if tf not in TIMEFRAME_TO_KLTYPE:
            raise ValueError(f"不支持的周期 {tf!r}")

    end_date = end or datetime.now().strftime("%Y-%m-%d")
    host, port = opend_address()
    bars_base = Path(bars_root)
    summary_files: list[dict[str, Any]] = []

    with closing(OpenQuoteContext(host=host, port=port)) as quote_ctx:
        quota_info = check_kl_quota(quote_ctx, target_symbols)
        for sym in target_symbols:
            mkt_code = sym_to_mkt[sym]
            for tf in tf_list:
                csv_path = bars_base / mkt_code / tf / f"{sym}.csv"
                existing = _read_existing_bars(csv_path)
                if start is not None:
                    req_start = start
                elif existing:
                    req_start = min(existing.keys())[:10]
                else:
                    days = DEFAULT_LOOKBACK_DAYS.get(tf, 180)
                    req_start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

                fetched = fetch_kline_rows(
                    quote_ctx,
                    sym,
                    tf,
                    start=req_start,
                    end=end_date,
                    sleep_sec=sleep_sec,
                )
                _validate_fetched_bars(sym, tf, fetched, existing)
                total_rows = _write_bars_atomic(csv_path, fetched)
                summary_files.append(
                    {
                        "symbol": sym,
                        "market": mkt_code,
                        "timeframe": tf,
                        "path": str(csv_path),
                        "fetched": len(fetched),
                        "total": total_rows,
                    }
                )
                if sleep_sec > 0:
                    time.sleep(sleep_sec)

        lot_sizes: dict[str, int] = {}
        if include_lot_sizes:
            by_market: dict[str, list[str]] = {"US": [], "HK": []}
            for sym in target_symbols:
                by_market[sym_to_mkt[sym]].append(sym)
            lot_sizes = sync_lot_sizes(quote_ctx, by_market, lot_sizes_path)

    return {
        "quota": {
            "used": quota_info.get("used_quota"),
            "remain": quota_info.get("remain_quota"),
        },
        "files": summary_files,
        "lot_sizes": lot_sizes,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="同步富途港美股白名单历史 K 线与 lot_size")
    parser.add_argument("--market", default="ALL", choices=("ALL", "US", "HK"), help="按市场过滤")
    parser.add_argument("--symbols", default=None, help="逗号分隔的标的代码，如 US.SPY,HK.00700")
    parser.add_argument("--timeframes", default="60m,1d", help="逗号分隔的周期，如 60m,1d")
    parser.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD（默认增量或按周期回溯）")
    parser.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--skip-lot-size", action="store_true", help="跳过同步 lot_size")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    timeframes = [t.strip() for t in args.timeframes.split(",") if t.strip()]
    try:
        result = sync_bars(
            market=args.market,
            symbols=symbols,
            timeframes=timeframes,
            start=args.start,
            end=args.end,
            include_lot_sizes=not args.skip_lot_size,
        )
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"同步失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
