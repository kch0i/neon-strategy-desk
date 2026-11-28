"""富途模拟盘执行器（物理隔离实盘）。

安全锁：
1. 仅允许 TrdEnv.SIMULATE，严禁任何 REAL 环境调用。
2. 仅允许白名单模拟盘账户 {HK: 9368829, US: 10842500}。
3. 严禁调用 unlock_trade 或读取任何实盘交易密码。
4. 默认处于 dry-run 模式，仅记录审计日志而不发单；仅显式传 --execute 才向模拟盘发限价单。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from futu import (
    RET_OK,
    ModifyOrderOp,
    OpenQuoteContext,
    OpenSecTradeContext,
    OrderStatus,
    OrderType,
    TrdEnv,
    TrdMarket,
    TrdSide,
)

from exec.state import DailyRiskState, ExecutionStateStore, StateStoreError, SymbolGuard
from neon_desk.data import load_csv
from neon_desk.gates import split_index
from neon_desk.signals import build_positions, validate_params
from risk.engine import AccountSnapshot, RiskConfig, RiskDecision, TradeProposal, evaluate_trade

REPO_ROOT = Path(__file__).resolve().parents[1]

# 物理隔离白名单：严禁修改或通过环境变量绕过
SIM_ACCOUNTS: dict[str, int] = {
    "HK": 9368829,
    "US": 10842500,
}

TRD_MARKET_ENUM = {
    "HK": TrdMarket.HK,
    "US": TrdMarket.US,
}

MARKET_TIMEZONES = {
    "HK": ZoneInfo("Asia/Hong_Kong"),
    "US": ZoneInfo("America/New_York"),
}

TRD_SIDE_MAP = {
    "BUY": TrdSide.BUY,
    "BUY_BACK": TrdSide.BUY,
    "SELL": TrdSide.SELL,
    "SELL_SHORT": TrdSide.SELL,
}

ACTIVE_ORDER_STATUSES = {
    str(OrderStatus.WAITING_SUBMIT),
    str(OrderStatus.SUBMITTING),
    str(OrderStatus.SUBMITTED),
    str(OrderStatus.FILLED_PART),
    str(OrderStatus.CANCELLING_PART),
    str(OrderStatus.CANCELLING_ALL),
    "WAITING_SUBMIT",
    "SUBMITTING",
    "SUBMITTED",
    "FILLED_PART",
    "CANCELLING_PART",
    "CANCELLING_ALL",
}

TIMEFRAME_MINUTES = {
    "1d": 1440,
    "60m": 60,
    "15m": 15,
    "5m": 5,
}

ALLOWED_STRATEGY_KEYS = {
    "strategy_id",
    "symbol",
    "market",
    "timeframe",
    "family",
    "params",
    "stop_loss_pct",
}

DEFAULT_APPROVED_PATH = REPO_ROOT / "config" / "approved_strategies.json"
DEFAULT_BARS_ROOT = REPO_ROOT / "data" / "bars"
DEFAULT_LOT_SIZES_PATH = REPO_ROOT / "data" / "meta" / "lot_sizes.json"
DEFAULT_AUDIT_LOG = REPO_ROOT / "logs" / "orders.jsonl"
DEFAULT_STATE_DB_PATH = REPO_ROOT / "data" / "meta" / "execution.sqlite3"


def _opend_address() -> tuple[str, int]:
    host = os.environ.get("FUTU_OPEND_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.environ.get("FUTU_OPEND_PORT", "11111").strip() or "11111"
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"FUTU_OPEND_PORT 必须是整数，当前为 {raw_port!r}") from exc
    return host, port


def _assert_sim_account(market: str) -> tuple[str, int]:
    """校验市场与模拟盘白名单账户，物理阻断非白名单账户。"""
    mkt = market.strip().upper()
    if mkt not in SIM_ACCOUNTS:
        raise ValueError(f"不支持的市场 {market!r}，仅允许 {sorted(SIM_ACCOUNTS)}")
    return mkt, SIM_ACCOUNTS[mkt]


def _market_now(market: str) -> datetime:
    return datetime.now(MARKET_TIMEZONES[market])


def _session_date(market: str) -> str:
    return _market_now(market).date().isoformat()


def load_approved_strategies(path: str | Path = DEFAULT_APPROVED_PATH) -> list[dict[str, Any]]:
    """读取并严格校验人工放行的策略列表（禁止 seasonality、重复标的、未知止损字段）。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到策略放行配置文件: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{file_path} 必须是 JSON 列表")

    seen_pairs: set[tuple[str, str]] = set()
    validated: list[dict[str, Any]] = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(f"第 {idx + 1} 条放行策略必须是对象")
        unknown_keys = set(entry.keys()) - ALLOWED_STRATEGY_KEYS
        if unknown_keys:
            raise ValueError(f"第 {idx + 1} 条策略存在不支持的字段: {sorted(unknown_keys)}")
        for req in ("strategy_id", "symbol", "market", "family", "params"):
            if req not in entry:
                raise ValueError(f"第 {idx + 1} 条策略缺少必填字段 {req!r}")

        family = str(entry["family"]).strip()
        if family == "seasonality":
            raise ValueError(f"第 {idx + 1} 条策略 ({entry['strategy_id']}) 属于 seasonality，禁止自动实盘/模拟盘执行")
        mkt, _ = _assert_sim_account(str(entry["market"]))
        symbol = str(entry["symbol"]).strip()
        if not symbol:
            raise ValueError(f"第 {idx + 1} 条策略 symbol 不能为空")
        pair = (mkt, symbol)
        if pair in seen_pairs:
            raise ValueError(f"放行列表存在重复的 (market, symbol): {pair}")
        seen_pairs.add(pair)

        stop_loss_pct = float(entry.get("stop_loss_pct", 0.05))
        if not math.isfinite(stop_loss_pct) or not (0.0 < stop_loss_pct < 1.0):
            raise ValueError(
                f"第 {idx + 1} 条策略 stop_loss_pct 必须满足 0 < stop_loss_pct < 1，当前 {stop_loss_pct!r}"
            )
        cleaned_params = validate_params(family, dict(entry["params"]))
        validated.append(
            {
                "strategy_id": str(entry["strategy_id"]).strip(),
                "symbol": symbol,
                "market": mkt,
                "timeframe": str(entry.get("timeframe", "60m")).strip(),
                "family": family,
                "params": cleaned_params,
                "stop_loss_pct": stop_loss_pct,
            }
        )
    return validated


def load_lot_sizes(path: str | Path = DEFAULT_LOT_SIZES_PATH) -> dict[str, int]:
    """读取每手股数缓存；缺失时返回空字典。"""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return {str(k): int(v) for k, v in data.items()}


def _append_audit_log(record: dict[str, Any], log_path: str | Path = DEFAULT_AUDIT_LOG) -> None:
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _query_account_funds(trd_ctx: OpenSecTradeContext, market: str, acc_id: int) -> tuple[float, float]:
    ret, acc_df = trd_ctx.accinfo_query(trd_env=TrdEnv.SIMULATE, acc_id=acc_id)
    if ret != RET_OK or acc_df is None or acc_df.empty:
        raise RuntimeError(f"查询模拟盘账户 {acc_id} ({market}) 资金失败: {acc_df}")
    row = acc_df.iloc[0]
    net_asset = float(row.get("total_assets", 0.0) or 0.0)
    cash = float(row.get("cash", row.get("avl_withdrawal_cash", 0.0)) or 0.0)
    return net_asset, cash


def _query_symbol_position(
    trd_ctx: OpenSecTradeContext, market: str, acc_id: int, symbol: str
) -> tuple[int, int]:
    """按 position_side 解析有符号持仓与可卖数量，拒绝未知方向、碎股或多空并存。"""
    ret_pos, pos_df = trd_ctx.position_list_query(code=symbol, trd_env=TrdEnv.SIMULATE, acc_id=acc_id)
    if ret_pos != RET_OK:
        raise RuntimeError(f"查询模拟盘账户 {acc_id} ({symbol}) 持仓失败: {pos_df}")
    signed_qty = 0
    can_sell_total = 0
    saw_long = False
    saw_short = False
    if pos_df is not None and not pos_df.empty:
        for _, prow in pos_df.iterrows():
            if str(prow.get("code", "")).strip() != symbol:
                continue
            raw_qty = float(prow.get("qty", 0.0) or 0.0)
            if not math.isfinite(raw_qty) or abs(raw_qty - round(raw_qty)) > 1e-6:
                raise RuntimeError(f"{symbol} 持仓股数异常（非有限整数）: {raw_qty!r}")
            abs_qty = abs(int(round(raw_qty)))
            if abs_qty == 0:
                continue
            side_str = str(prow.get("position_side", "")).strip().upper()
            if side_str == "LONG":
                saw_long = True
                signed_qty += abs_qty
            elif side_str == "SHORT":
                saw_short = True
                signed_qty -= abs_qty
            else:
                raise RuntimeError(f"{symbol} 持仓方向 position_side 未知: {side_str!r}")
            raw_can_sell = prow.get("can_sell_qty", abs_qty)
            can_sell_val = abs_qty if raw_can_sell is None else float(raw_can_sell)
            if not math.isfinite(can_sell_val) or abs(can_sell_val - round(can_sell_val)) > 1e-6:
                raise RuntimeError(f"{symbol} 可卖股数异常: {raw_can_sell!r}")
            can_sell_total += max(0, int(round(can_sell_val)))

    if saw_long and saw_short:
        raise RuntimeError(f"{symbol} ({market}) 存在多空持仓并存冲突")
    return signed_qty, can_sell_total


def _query_active_orders(
    trd_ctx: OpenSecTradeContext, acc_id: int, symbol: str
) -> list[dict[str, Any]]:
    """查询指定标的当前未终结的活动挂单。"""
    ret, ord_df = trd_ctx.order_list_query(code=symbol, trd_env=TrdEnv.SIMULATE, acc_id=acc_id)
    if ret != RET_OK:
        raise RuntimeError(f"查询模拟盘账户 {acc_id} ({symbol}) 挂单失败: {ord_df}")
    active: list[dict[str, Any]] = []
    if ord_df is None or ord_df.empty:
        return active
    for _, row in ord_df.iterrows():
        if str(row.get("code", "")).strip() != symbol:
            continue
        status_str = str(row.get("order_status", "")).strip()
        if status_str in ACTIVE_ORDER_STATUSES:
            qty = int(round(float(row.get("qty", 0) or 0)))
            dealt = int(round(float(row.get("dealt_qty", 0) or 0)))
            rem = max(0, qty - dealt)
            active.append(
                {
                    "order_id": str(row.get("order_id", "")).strip(),
                    "order_status": status_str,
                    "remaining_qty": rem,
                }
            )
    return active


def _cancel_active_orders(
    trd_ctx: OpenSecTradeContext, acc_id: int, symbol: str, active_orders: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """撤销冲突活动挂单并重新查询确认是否仍有残留挂单。"""
    for order in active_orders:
        oid = order["order_id"]
        if not oid:
            continue
        ret, msg = trd_ctx.modify_order(
            ModifyOrderOp.CANCEL,
            order_id=oid,
            qty=0,
            price=0,
            trd_env=TrdEnv.SIMULATE,
            acc_id=acc_id,
        )
        if ret != RET_OK:
            raise RuntimeError(f"撤单失败 ({symbol} order_id={oid}): {msg}")
    return _query_active_orders(trd_ctx, acc_id, symbol)


def _fetch_snapshots(
    quote_ctx: OpenQuoteContext, symbols: list[str]
) -> dict[str, dict[str, Any]]:
    """批量获取未复权实时快照报价、更新时间与停牌标记。"""
    if not symbols:
        return {}
    ret, snap_df = quote_ctx.get_market_snapshot(symbols)
    if ret != RET_OK or snap_df is None or snap_df.empty:
        raise RuntimeError(f"获取实时快照报价失败: {snap_df}")
    snapshots: dict[str, dict[str, Any]] = {}
    for _, row in snap_df.iterrows():
        code = str(row.get("code", "")).strip()
        if not code:
            continue
        snapshots[code] = {
            "last_price": float(row.get("last_price", 0.0) or 0.0),
            "update_time": str(row.get("update_time", "")).strip(),
            "suspension": bool(row.get("suspension", False)),
        }
    return snapshots


def _is_quote_stale(update_time: str, market: str, max_age_minutes: int = 30) -> bool:
    if not update_time:
        return True
    try:
        dt = datetime.fromisoformat(update_time)
    except ValueError:
        return True
    tz = MARKET_TIMEZONES[market]
    local_dt = dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)
    age = _market_now(market) - local_dt
    return age > timedelta(minutes=max_age_minutes)


def _load_closed_bars_signal(
    entry: dict[str, Any], bars_root: Path
) -> tuple[int, bool]:
    """读取本地已收盘 K 线并计算最新目标方向，返回 (raw_direction, bars_stale)。"""
    symbol = entry["symbol"]
    market = entry["market"]
    timeframe = entry["timeframe"]
    family = entry["family"]
    params = entry["params"]
    csv_path = bars_root / market / timeframe / f"{symbol}.csv"
    mkt_data = load_csv(csv_path, symbol, market=market, timeframe=timeframe)

    close = mkt_data.close
    weekdays = mkt_data.weekdays
    dates = mkt_data.dates

    tz = MARKET_TIMEZONES[market]
    now_local = _market_now(market)
    if timeframe != "1d" and len(dates) > 0:
        bar_mins = TIMEFRAME_MINUTES.get(timeframe, 60)
        last_dt = datetime.fromisoformat(dates[-1]).replace(tzinfo=tz)
        if last_dt + timedelta(minutes=bar_mins) > now_local:
            close = close[:-1]
            weekdays = weekdays[:-1]
            dates = dates[:-1]

    if len(close) < 2:
        raise RuntimeError(f"{symbol} ({timeframe}) 过滤未收盘 K 线后数据不足")

    last_bar_dt = datetime.fromisoformat(dates[-1])
    if last_bar_dt.tzinfo is None:
        last_bar_dt = last_bar_dt.replace(tzinfo=tz)
    max_bar_age = timedelta(days=5) if timeframe == "1d" else timedelta(days=4)
    bars_stale = (now_local - last_bar_dt) > max_bar_age

    is_end = split_index(len(close), 0.70)
    positions, _ = build_positions(
        family,
        close,
        params,
        weekdays=weekdays,
        is_end=is_end,
    )
    return int(np.sign(positions[-1])), bars_stale


def run_execution_tick(
    *,
    execute: bool = False,
    approved_path: str | Path = DEFAULT_APPROVED_PATH,
    bars_root: str | Path = DEFAULT_BARS_ROOT,
    lot_sizes_path: str | Path = DEFAULT_LOT_SIZES_PATH,
    audit_log_path: str | Path = DEFAULT_AUDIT_LOG,
    state_db_path: str | Path = DEFAULT_STATE_DB_PATH,
) -> list[dict[str, Any]]:
    """执行一轮模拟盘信号计算、止损置顶检查、风控校验与（可选）限价单发送。"""
    strategies = load_approved_strategies(approved_path)
    if not strategies:
        return []

    lot_sizes = load_lot_sizes(lot_sizes_path)
    host, port = _opend_address()
    bars_base = Path(bars_root)
    risk_cfg = RiskConfig()
    results: list[dict[str, Any]] = []

    try:
        store: ExecutionStateStore | None = ExecutionStateStore(state_db_path)
    except StateStoreError:
        store = None

    all_symbols = [entry["symbol"] for entry in strategies]
    with closing(OpenQuoteContext(host=host, port=port)) as quote_ctx:
        snapshots = _fetch_snapshots(quote_ctx, all_symbols)

    contexts: dict[str, OpenSecTradeContext] = {}
    daily_states: dict[str, DailyRiskState] = {}
    try:
        for entry in strategies:
            strategy_id = entry["strategy_id"]
            symbol = entry["symbol"]
            mkt = entry["market"]
            acc_id = SIM_ACCOUNTS[mkt]

            snap = snapshots.get(symbol)
            if not snap or not math.isfinite(snap["last_price"]) or snap["last_price"] <= 0:
                raise RuntimeError(f"缺少 {symbol} 有效实时快照报价")
            if snap["suspension"]:
                record = {
                    "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "mode": "EXECUTE" if execute else "DRY_RUN",
                    "trd_env": "SIMULATE",
                    "acc_id": acc_id,
                    "strategy_id": strategy_id,
                    "symbol": symbol,
                    "market": mkt,
                    "raw_direction": 0,
                    "target_direction": 0,
                    "stop_triggered": False,
                    "price": snap["last_price"],
                    "current_qty": 0,
                    "decision": "REJECTED",
                    "side": "NONE",
                    "qty": 0,
                    "reason": "标的处于停牌状态，跳过本轮执行",
                    "order_id": None,
                }
                _append_audit_log(record, audit_log_path)
                results.append(record)
                continue

            snap_price = float(snap["last_price"])
            quote_stale = _is_quote_stale(snap["update_time"], mkt)

            if mkt not in contexts:
                contexts[mkt] = OpenSecTradeContext(
                    filter_trdmarket=TRD_MARKET_ENUM[mkt],
                    host=host,
                    port=port,
                )
            trd_ctx = contexts[mkt]

            net_asset, cash = _query_account_funds(trd_ctx, mkt, acc_id)
            if mkt not in daily_states:
                session_date = _session_date(mkt)
                if store is None:
                    daily_states[mkt] = DailyRiskState(
                        acc_id=acc_id,
                        market=mkt,
                        session_date=session_date,
                        opening_equity=0.0,
                        peak_equity=0.0,
                        daily_drawdown=0.0,
                        halted=True,
                        baseline_valid=False,
                    )
                else:
                    try:
                        daily_states[mkt] = store.update_and_get_daily_state(
                            acc_id,
                            mkt,
                            session_date,
                            net_asset,
                            max_drawdown_limit=risk_cfg.max_daily_drawdown,
                        )
                    except StateStoreError:
                        daily_states[mkt] = DailyRiskState(
                            acc_id=acc_id,
                            market=mkt,
                            session_date=session_date,
                            opening_equity=0.0,
                            peak_equity=0.0,
                            daily_drawdown=0.0,
                            halted=True,
                            baseline_valid=False,
                        )
            d_state = daily_states[mkt]

            current_qty, can_sell_qty = _query_symbol_position(trd_ctx, mkt, acc_id, symbol)
            active_orders = _query_active_orders(trd_ctx, acc_id, symbol)
            open_order_qty = sum(item["remaining_qty"] for item in active_orders)

            guard: SymbolGuard | None = None
            if store is not None:
                try:
                    guard = store.get_symbol_guard(acc_id, symbol)
                    if guard is not None:
                        active_ids = {item["order_id"] for item in active_orders if item["order_id"]}
                        if guard.pending_order_id and guard.pending_order_id not in active_ids and not active_orders:
                            store.clear_pending_intent(acc_id, symbol, guard.pending_intent_id)
                            guard = store.get_symbol_guard(acc_id, symbol)
                        elif guard.pending_intent_id and not guard.pending_order_id:
                            open_order_qty = max(open_order_qty, 1)
                except StateStoreError:
                    guard = None
                    open_order_qty = max(open_order_qty, 1)

            # 1. 止损置顶检查（先于 K 线信号与行情过期阻断）
            stop_triggered = False
            stop_locked_dir = guard.stop_locked_dir if guard is not None else 0
            if current_qty != 0 and guard is not None and guard.stop_price is not None:
                if current_qty > 0 and snap_price <= guard.stop_price:
                    stop_triggered = True
                    stop_locked_dir = 1
                elif current_qty < 0 and snap_price >= guard.stop_price:
                    stop_triggered = True
                    stop_locked_dir = -1

            raw_direction, bars_stale = _load_closed_bars_signal(entry, bars_base)
            target_dir = 0 if (mkt == "HK" and raw_direction < 0) else raw_direction

            if stop_triggered:
                target_dir = 0
                if store is not None:
                    try:
                        store.update_position_guard(
                            acc_id,
                            symbol,
                            strategy_id,
                            entry_price=guard.entry_price if guard else None,
                            stop_price=guard.stop_price if guard else None,
                            target_qty=0,
                            stop_locked_dir=stop_locked_dir,
                        )
                    except StateStoreError:
                        pass
            elif stop_locked_dir != 0:
                if target_dir == stop_locked_dir:
                    target_dir = 0
                else:
                    stop_locked_dir = 0
                    if store is not None:
                        try:
                            store.update_position_guard(
                                acc_id,
                                symbol,
                                strategy_id,
                                entry_price=guard.entry_price if guard else None,
                                stop_price=guard.stop_price if guard else None,
                                target_qty=current_qty,
                                stop_locked_dir=0,
                            )
                        except StateStoreError:
                            pass

            # 风险减少动作判定：平仓/反手先撤冲突挂单
            is_exit_or_reverse = (target_dir == 0 and current_qty != 0) or (
                current_qty != 0 and ((target_dir > 0 and current_qty < 0) or (target_dir < 0 and current_qty > 0))
            )
            if execute and is_exit_or_reverse and active_orders:
                active_orders = _cancel_active_orders(trd_ctx, acc_id, symbol, active_orders)
                open_order_qty = sum(item["remaining_qty"] for item in active_orders)
                current_qty, can_sell_qty = _query_symbol_position(trd_ctx, mkt, acc_id, symbol)
                if active_orders:
                    raise RuntimeError(f"{symbol} 撤单后仍有活动挂单，中止本轮退出")

            lot_size = lot_sizes.get(symbol, 1)
            lot_missing_for_hk_open = (mkt == "HK" and symbol not in lot_sizes and current_qty == 0 and target_dir > 0)

            # 行情或 K 线过期只阻止开新仓，不阻断止损或风险减少
            is_opening = current_qty == 0 and target_dir != 0
            if is_opening and (quote_stale or bars_stale or lot_missing_for_hk_open):
                reasons = []
                if quote_stale:
                    reasons.append("实时快照报价过期")
                if bars_stale:
                    reasons.append("本地 K 线数据过期")
                if lot_missing_for_hk_open:
                    reasons.append("缺少港股 lot_size 缓存")
                decision = RiskDecision(
                    status="REJECTED",
                    side="NONE",
                    qty=0,
                    reason="；".join(reasons) + "，禁止开新仓",
                )
            else:
                account = AccountSnapshot(
                    acc_id=acc_id,
                    market=mkt,
                    net_asset=net_asset,
                    cash=cash,
                    daily_drawdown=d_state.daily_drawdown,
                    current_qty=current_qty,
                    can_sell_qty=can_sell_qty,
                    open_order_qty=open_order_qty,
                    halted=d_state.halted,
                    baseline_valid=d_state.baseline_valid,
                )
                proposal = TradeProposal(
                    strategy_id=strategy_id,
                    symbol=symbol,
                    market=mkt,
                    target_direction=target_dir,
                    price=snap_price,
                    lot_size=max(1, lot_size),
                    stop_loss_pct=entry["stop_loss_pct"],
                )
                decision = evaluate_trade(proposal, account, risk_cfg)

            order_id: str | None = None
            mode = "EXECUTE" if execute else "DRY_RUN"
            if execute and decision.status == "APPROVED":
                if store is None:
                    decision = RiskDecision(
                        status="REJECTED",
                        side="NONE",
                        qty=0,
                        reason="状态库不可用，禁止实盘/模拟盘发单",
                    )
                else:
                    intent_id = uuid.uuid4().hex
                    if not store.claim_pending_intent(acc_id, symbol, strategy_id, intent_id):
                        decision = RiskDecision(
                            status="REJECTED",
                            side="NONE",
                            qty=0,
                            reason="存在未清理的并发在途意图，禁止重复发单",
                        )
                    else:
                        trd_side = TRD_SIDE_MAP[decision.side]
                        try:
                            ret, order_df = trd_ctx.place_order(
                                price=snap_price,
                                qty=decision.qty,
                                code=symbol,
                                trd_side=trd_side,
                                order_type=OrderType.NORMAL,
                                trd_env=TrdEnv.SIMULATE,
                                acc_id=acc_id,
                                remark=f"neon:{strategy_id[:40]}",
                            )
                        except Exception as exc:
                            raise RuntimeError(f"模拟盘下单异常（已锁存意图 {intent_id}）: {exc}") from exc
                        if ret != RET_OK:
                            store.clear_pending_intent(acc_id, symbol, intent_id)
                            raise RuntimeError(f"模拟盘下单失败 ({symbol} {decision.side} {decision.qty}): {order_df}")
                        if order_df is not None and not order_df.empty:
                            order_id = str(order_df.iloc[0].get("order_id", "")).strip() or None
                        store.mark_pending_order(acc_id, symbol, intent_id, order_id)
                        if decision.side in ("BUY", "SELL_SHORT"):
                            stop_px = (
                                snap_price * (1.0 - entry["stop_loss_pct"])
                                if decision.side == "BUY"
                                else snap_price * (1.0 + entry["stop_loss_pct"])
                            )
                            signed_target = decision.qty if decision.side == "BUY" else -decision.qty
                            store.update_position_guard(
                                acc_id,
                                symbol,
                                strategy_id,
                                entry_price=snap_price,
                                stop_price=round(stop_px, 6),
                                target_qty=signed_target,
                            )

            record = {
                "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "mode": mode,
                "trd_env": "SIMULATE",
                "acc_id": acc_id,
                "strategy_id": strategy_id,
                "symbol": symbol,
                "market": mkt,
                "raw_direction": raw_direction,
                "target_direction": target_dir,
                "stop_triggered": stop_triggered,
                "price": snap_price,
                "current_qty": current_qty,
                "decision": decision.status,
                "side": decision.side,
                "qty": decision.qty,
                "reason": decision.reason,
                "order_id": order_id,
            }
            _append_audit_log(record, audit_log_path)
            results.append(record)
    finally:
        for ctx in contexts.values():
            ctx.close()
    return results


def premarket_check(
    *,
    approved_path: str | Path = DEFAULT_APPROVED_PATH,
    state_db_path: str | Path = DEFAULT_STATE_DB_PATH,
) -> dict[str, Any]:
    """盘前自检：核对 OpenD、K 线额度、白名单模拟盘账户并初始化当日风控基准。"""
    host, port = _opend_address()
    strategies = load_approved_strategies(approved_path)
    with closing(OpenQuoteContext(host=host, port=port)) as quote_ctx:
        ret_q, quota_data = quote_ctx.get_history_kl_quota(get_detail=False)
        if ret_q != RET_OK:
            raise RuntimeError(f"盘前查询 K 线额度失败: {quota_data}")

    store = ExecutionStateStore(state_db_path)
    accounts_status: dict[str, Any] = {}
    for mkt, acc_id in SIM_ACCOUNTS.items():
        with closing(
            OpenSecTradeContext(filter_trdmarket=TRD_MARKET_ENUM[mkt], host=host, port=port)
        ) as trd_ctx:
            net_asset, cash = _query_account_funds(trd_ctx, mkt, acc_id)
            session_date = _session_date(mkt)
            daily_state = store.init_daily_baseline(acc_id, mkt, session_date, net_asset)
            accounts_status[mkt] = {
                "acc_id": acc_id,
                "trd_env": "SIMULATE",
                "session_date": session_date,
                "net_asset": net_asset,
                "cash": cash,
                "opening_equity": daily_state.opening_equity,
                "peak_equity": daily_state.peak_equity,
                "halted": daily_state.halted,
            }

    return {
        "opend": f"{host}:{port}",
        "quota": quota_data,
        "sim_accounts": accounts_status,
        "approved_strategies": len(strategies),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="富途模拟盘执行器（默认 dry-run，不发真实订单）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="仅计算信号与风控并写审计日志（默认）")
    mode.add_argument("--execute", action="store_true", help="显式开启模拟盘限价单发送")
    parser.add_argument("--approved", default=str(DEFAULT_APPROVED_PATH), help="人工放行策略 JSON 路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        records = run_execution_tick(execute=bool(args.execute), approved_path=args.approved)
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        return 1
    if not records:
        print("approved_strategies.json 为空，本轮无待执行策略。")
    else:
        print(json.dumps(records, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
