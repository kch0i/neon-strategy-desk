"""轻量执行状态库（基于标准库 sqlite3）。

仅维护两张精简表：`daily_risk_state` 与 `symbol_guard`。
通过短事务 `BEGIN IMMEDIATE` 防止多进程并发重复下单；
当状态库损坏、不可读或缺失当日有效基准时，显式返回不可信状态，
由风控与执行层禁止新增风险、仅允许风险减少动作。
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_DB_PATH = REPO_ROOT / "data" / "meta" / "execution.sqlite3"


class StateStoreError(RuntimeError):
    """状态库不可读、损坏或事务失败异常。"""


@dataclass(frozen=True)
class DailyRiskState:
    """当日账户风险基准与熔断状态。"""

    acc_id: int
    market: str
    session_date: str
    opening_equity: float
    peak_equity: float
    daily_drawdown: float
    halted: bool
    baseline_valid: bool


@dataclass(frozen=True)
class SymbolGuard:
    """单标的止损价、锁方向与在途意图状态。"""

    acc_id: int
    symbol: str
    strategy_id: str
    entry_price: float | None
    stop_price: float | None
    target_qty: int
    stop_locked_dir: int
    pending_intent_id: str | None
    pending_order_id: str | None
    updated_at: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ExecutionStateStore:
    """使用 SQLite 短事务持久化模拟盘风控基准与标的状态。"""

    def __init__(self, db_path: str | Path = DEFAULT_STATE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._ensure_schema()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
        except (sqlite3.Error, OSError) as exc:
            raise StateStoreError(f"状态库打开或加锁失败 ({self.db_path}): {exc}") from exc
        try:
            yield conn
            conn.execute("COMMIT")
        except Exception as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if isinstance(exc, StateStoreError):
                raise
            if isinstance(exc, sqlite3.Error):
                raise StateStoreError(f"状态库事务失败 ({self.db_path}): {exc}") from exc
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_risk_state (
                    acc_id INTEGER NOT NULL,
                    market TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    opening_equity REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    halted INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (acc_id, market, session_date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS symbol_guard (
                    acc_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    entry_price REAL,
                    stop_price REAL,
                    target_qty INTEGER NOT NULL DEFAULT 0,
                    stop_locked_dir INTEGER NOT NULL DEFAULT 0,
                    pending_intent_id TEXT,
                    pending_order_id TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (acc_id, symbol)
                )
                """
            )

    def init_daily_baseline(
        self, acc_id: int, market: str, session_date: str, equity: float
    ) -> DailyRiskState:
        """盘前初始化当日净值基准；若已存在则仅更新更高的峰值。"""
        if equity <= 0:
            raise ValueError(f"初始化基准净值必须为正数，当前为 {equity!r}")
        now = _utc_now()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT opening_equity, peak_equity, halted
                FROM daily_risk_state
                WHERE acc_id = ? AND market = ? AND session_date = ?
                """,
                (acc_id, market, session_date),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO daily_risk_state
                        (acc_id, market, session_date, opening_equity, peak_equity, halted, updated_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?)
                    """,
                    (acc_id, market, session_date, equity, equity, now),
                )
                opening, peak, halted = equity, equity, False
            else:
                opening = float(row["opening_equity"])
                peak = max(float(row["peak_equity"]), equity)
                halted = bool(row["halted"])
                conn.execute(
                    """
                    UPDATE daily_risk_state
                    SET peak_equity = ?, updated_at = ?
                    WHERE acc_id = ? AND market = ? AND session_date = ?
                    """,
                    (peak, now, acc_id, market, session_date),
                )
        dd = max(0.0, (peak - equity) / peak) if peak > 0 else 0.0
        return DailyRiskState(
            acc_id=acc_id,
            market=market,
            session_date=session_date,
            opening_equity=opening,
            peak_equity=peak,
            daily_drawdown=dd,
            halted=halted,
            baseline_valid=opening > 0 and peak > 0,
        )

    def update_and_get_daily_state(
        self,
        acc_id: int,
        market: str,
        session_date: str,
        current_equity: float,
        *,
        max_drawdown_limit: float = 0.02,
    ) -> DailyRiskState:
        """盘中更新峰值净值并计算当日回撤；缺失当日基准时返回 baseline_valid=False。"""
        now = _utc_now()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT opening_equity, peak_equity, halted
                FROM daily_risk_state
                WHERE acc_id = ? AND market = ? AND session_date = ?
                """,
                (acc_id, market, session_date),
            ).fetchone()
            if row is None:
                return DailyRiskState(
                    acc_id=acc_id,
                    market=market,
                    session_date=session_date,
                    opening_equity=0.0,
                    peak_equity=0.0,
                    daily_drawdown=0.0,
                    halted=True,
                    baseline_valid=False,
                )
            opening = float(row["opening_equity"])
            peak = float(row["peak_equity"])
            if opening <= 0 or peak <= 0 or current_equity <= 0:
                return DailyRiskState(
                    acc_id=acc_id,
                    market=market,
                    session_date=session_date,
                    opening_equity=opening,
                    peak_equity=peak,
                    daily_drawdown=0.0,
                    halted=True,
                    baseline_valid=False,
                )
            new_peak = max(peak, current_equity)
            dd = max(0.0, (new_peak - current_equity) / new_peak)
            halted = bool(row["halted"]) or (dd >= max_drawdown_limit)
            conn.execute(
                """
                UPDATE daily_risk_state
                SET peak_equity = ?, halted = ?, updated_at = ?
                WHERE acc_id = ? AND market = ? AND session_date = ?
                """,
                (new_peak, int(halted), now, acc_id, market, session_date),
            )
        return DailyRiskState(
            acc_id=acc_id,
            market=market,
            session_date=session_date,
            opening_equity=opening,
            peak_equity=new_peak,
            daily_drawdown=dd,
            halted=halted,
            baseline_valid=True,
        )

    def get_symbol_guard(self, acc_id: int, symbol: str) -> SymbolGuard | None:
        """读取单标的执行守卫状态。"""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM symbol_guard WHERE acc_id = ? AND symbol = ?",
                (acc_id, symbol),
            ).fetchone()
            if row is None:
                return None
            return SymbolGuard(
                acc_id=int(row["acc_id"]),
                symbol=str(row["symbol"]),
                strategy_id=str(row["strategy_id"]),
                entry_price=None if row["entry_price"] is None else float(row["entry_price"]),
                stop_price=None if row["stop_price"] is None else float(row["stop_price"]),
                target_qty=int(row["target_qty"]),
                stop_locked_dir=int(row["stop_locked_dir"]),
                pending_intent_id=row["pending_intent_id"],
                pending_order_id=row["pending_order_id"],
                updated_at=str(row["updated_at"]),
            )

    def claim_pending_intent(
        self, acc_id: int, symbol: str, strategy_id: str, intent_id: str
    ) -> bool:
        """原子抢占下单意图；若已有未清理的在途意图或挂单，返回 False。"""
        now = _utc_now()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT pending_intent_id, pending_order_id FROM symbol_guard WHERE acc_id = ? AND symbol = ?",
                (acc_id, symbol),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO symbol_guard
                        (acc_id, symbol, strategy_id, entry_price, stop_price, target_qty,
                         stop_locked_dir, pending_intent_id, pending_order_id, updated_at)
                    VALUES (?, ?, ?, NULL, NULL, 0, 0, ?, NULL, ?)
                    """,
                    (acc_id, symbol, strategy_id, intent_id, now),
                )
                return True
            if row["pending_intent_id"] or row["pending_order_id"]:
                return False
            conn.execute(
                """
                UPDATE symbol_guard
                SET strategy_id = ?, pending_intent_id = ?, updated_at = ?
                WHERE acc_id = ? AND symbol = ?
                """,
                (strategy_id, intent_id, now, acc_id, symbol),
            )
            return True

    def mark_pending_order(
        self, acc_id: int, symbol: str, intent_id: str, order_id: str | None
    ) -> None:
        """记录券商返回的订单编号（若超时未确认订单号则保留 intent_id）。"""
        now = _utc_now()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE symbol_guard
                SET pending_order_id = ?, updated_at = ?
                WHERE acc_id = ? AND symbol = ? AND pending_intent_id = ?
                """,
                (order_id, now, acc_id, symbol, intent_id),
            )

    def clear_pending_intent(self, acc_id: int, symbol: str, intent_id: str | None = None) -> None:
        """清理已终结或撤单完成的在途意图与挂单号。"""
        now = _utc_now()
        with self._tx() as conn:
            if intent_id is None:
                conn.execute(
                    """
                    UPDATE symbol_guard
                    SET pending_intent_id = NULL, pending_order_id = NULL, updated_at = ?
                    WHERE acc_id = ? AND symbol = ?
                    """,
                    (now, acc_id, symbol),
                )
            else:
                conn.execute(
                    """
                    UPDATE symbol_guard
                    SET pending_intent_id = NULL, pending_order_id = NULL, updated_at = ?
                    WHERE acc_id = ? AND symbol = ? AND pending_intent_id = ?
                    """,
                    (now, acc_id, symbol, intent_id),
                )

    def update_position_guard(
        self,
        acc_id: int,
        symbol: str,
        strategy_id: str,
        *,
        entry_price: float | None,
        stop_price: float | None,
        target_qty: int,
        stop_locked_dir: int | None = None,
    ) -> None:
        """更新标的入场价、止损价、目标持仓及可选止损锁方向。"""
        now = _utc_now()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT stop_locked_dir FROM symbol_guard WHERE acc_id = ? AND symbol = ?",
                (acc_id, symbol),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO symbol_guard
                        (acc_id, symbol, strategy_id, entry_price, stop_price, target_qty,
                         stop_locked_dir, pending_intent_id, pending_order_id, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)
                    """,
                    (
                        acc_id,
                        symbol,
                        strategy_id,
                        entry_price,
                        stop_price,
                        int(target_qty),
                        0 if stop_locked_dir is None else int(stop_locked_dir),
                        now,
                    ),
                )
            else:
                locked = int(row["stop_locked_dir"]) if stop_locked_dir is None else int(stop_locked_dir)
                conn.execute(
                    """
                    UPDATE symbol_guard
                    SET strategy_id = ?, entry_price = ?, stop_price = ?, target_qty = ?,
                        stop_locked_dir = ?, updated_at = ?
                    WHERE acc_id = ? AND symbol = ?
                    """,
                    (strategy_id, entry_price, stop_price, int(target_qty), locked, now, acc_id, symbol),
                )
