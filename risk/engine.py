"""纯代码确定性风控墙。

仅使用 Python 标准库，不调用任何 AI 模型或外部网络接口。
所有下单动作必须先经过 `evaluate_trade` 校验，返回 APPROVED / REJECTED / NOOP。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

DecisionStatus = Literal["APPROVED", "REJECTED", "NOOP"]
OrderSide = Literal["BUY", "SELL", "SELL_SHORT", "BUY_BACK", "NONE"]


@dataclass(frozen=True)
class TradeProposal:
    """交易意图输入：描述策略产出的目标方向、参考价与每手股数。"""

    strategy_id: str
    symbol: str
    market: str
    target_direction: int  # 1 做多, 0 空仓/平仓, -1 做空
    price: float
    lot_size: int = 1
    stop_loss_pct: float = 0.05


@dataclass(frozen=True)
class AccountSnapshot:
    """账户快照：净值、可用资金、当日回撤与当前持仓数量。"""

    acc_id: int
    market: str
    net_asset: float
    cash: float
    daily_drawdown: float
    current_qty: int = 0
    can_sell_qty: int | None = None
    open_order_qty: int = 0
    halted: bool = False
    baseline_valid: bool = True


@dataclass(frozen=True)
class RiskConfig:
    """确定性风控参数配置。"""

    max_loss_pct: float = 0.005
    max_position_pct: float = 0.10
    max_daily_drawdown: float = 0.02


@dataclass(frozen=True)
class RiskDecision:
    """风控裁决结果。"""

    status: DecisionStatus
    side: OrderSide
    qty: int
    reason: str
    notional: float = 0.0


def _reject(reason: str) -> RiskDecision:
    return RiskDecision(status="REJECTED", side="NONE", qty=0, reason=reason, notional=0.0)


def _noop(reason: str) -> RiskDecision:
    return RiskDecision(status="NOOP", side="NONE", qty=0, reason=reason, notional=0.0)


def evaluate_trade(
    proposal: TradeProposal,
    account: AccountSnapshot,
    config: RiskConfig | None = None,
) -> RiskDecision:
    """根据确定性风控规则评估交易提案（风险减少动作优先于熔断与开仓限制）。"""
    cfg = config or RiskConfig()
    mkt = proposal.market.strip().upper()
    if mkt not in {"US", "HK"}:
        return _reject(f"不支持的市场 {proposal.market!r}")
    if mkt != account.market.strip().upper():
        return _reject(f"提案市场 {mkt} 与账户市场 {account.market} 不一致")
    if proposal.target_direction not in (-1, 0, 1):
        return _reject(f"非法目标方向 {proposal.target_direction!r}")
    if not math.isfinite(proposal.price) or proposal.price <= 0:
        return _reject(f"参考价格必须为正数，当前 {proposal.price!r}")
    if not math.isfinite(account.net_asset) or account.net_asset <= 0:
        return _reject(f"账户净值必须为正数，当前 {account.net_asset!r}")
    if not math.isfinite(account.daily_drawdown) or account.daily_drawdown < 0:
        return _reject(f"当日回撤数据异常: {account.daily_drawdown!r}")
    if not math.isfinite(proposal.stop_loss_pct) or not (0.0 < proposal.stop_loss_pct < 1.0):
        return _reject(f"止损比例必须满足 0 < stop_loss_pct < 1，当前 {proposal.stop_loss_pct!r}")
    if int(account.open_order_qty) < 0:
        return _reject(f"在途挂单数量异常: {account.open_order_qty!r}")
    if account.can_sell_qty is not None and int(account.can_sell_qty) < 0:
        return _reject(f"可卖数量异常: {account.can_sell_qty!r}")
    lot = int(proposal.lot_size) if mkt == "HK" else 1
    if lot < 1:
        return _reject(f"非法每手股数 lot_size={lot}")

    current_qty = int(account.current_qty)
    target_dir = int(proposal.target_direction)
    can_sell = abs(current_qty) if account.can_sell_qty is None else int(account.can_sell_qty)

    def _close_decision(qty_to_close: int, reason: str) -> RiskDecision:
        if current_qty > 0:
            actual_qty = min(qty_to_close, can_sell)
            if actual_qty <= 0:
                return _reject(f"{reason}，但可卖数量为 0")
            return RiskDecision(
                status="APPROVED",
                side="SELL",
                qty=actual_qty,
                reason=reason,
                notional=round(actual_qty * proposal.price, 4),
            )
        return RiskDecision(
            status="APPROVED",
            side="BUY_BACK",
            qty=qty_to_close,
            reason=reason,
            notional=round(qty_to_close * proposal.price, 4),
        )

    # 1. 优先处理风险减少动作（平仓 / 反手先平旧仓），不受熔断与缺失基准阻断
    if target_dir == 0:
        if current_qty == 0:
            return _noop("目标空仓且当前无持仓")
        return _close_decision(abs(current_qty), "平仓至空仓")

    if current_qty != 0 and ((target_dir > 0 and current_qty < 0) or (target_dir < 0 and current_qty > 0)):
        return _close_decision(abs(current_qty), f"先平掉反向持仓 ({current_qty}) 再按新方向评估")

    max_by_exposure = account.net_asset * cfg.max_position_pct
    max_by_loss = (account.net_asset * cfg.max_loss_pct) / proposal.stop_loss_pct
    risk_cap_budget = min(max_by_exposure, max_by_loss)

    # 2. 同向持仓核对（#12）：超限则减仓至安全上限，未超限则返回 NOOP（不自动补仓）
    if (target_dir > 0 and current_qty > 0) or (target_dir < 0 and current_qty < 0):
        max_shares = int(math.floor(risk_cap_budget / proposal.price))
        if mkt == "HK":
            max_shares = (max_shares // lot) * lot
        if abs(current_qty) > max_shares:
            reduce_qty = abs(current_qty) - max_shares
            return _close_decision(
                reduce_qty,
                f"同向持仓 ({abs(current_qty)}) 超出风控上限 ({max_shares})，减仓至安全上限",
            )
        return _noop(f"目标方向 ({target_dir}) 与当前持仓 ({current_qty}) 一致")

    # 3. 港股现金户禁空最终防线
    if mkt == "HK" and target_dir < 0:
        return _reject("港股模拟盘为现金户，禁止开空（仅允许做多或平仓）")

    # 4. 新开仓门禁：基准有效性、回撤熔断 (>= 2%)、在途挂单
    if not account.baseline_valid:
        return _reject("缺失当日有效净值基准，禁止开新仓")
    if account.halted or account.daily_drawdown >= cfg.max_daily_drawdown:
        return _reject(
            f"触发当日回撤熔断：当前回撤 {account.daily_drawdown:.2%} >= 上限 {cfg.max_daily_drawdown:.2%}"
        )
    if int(account.open_order_qty) > 0:
        return _reject(f"存在未终结活动挂单 ({account.open_order_qty} 股)，禁止重复开仓")

    budget = risk_cap_budget
    if target_dir > 0 and math.isfinite(account.cash):
        budget = min(budget, max(0.0, account.cash))

    raw_shares = int(math.floor(budget / proposal.price))
    if mkt == "HK":
        qty = (raw_shares // lot) * lot
        if qty < lot:
            return _reject(
                f"港股可买股数 {raw_shares} 不足 1 手（lot_size={lot}），预算 {budget:.2f}"
            )
    else:
        qty = raw_shares
        if qty < 1:
            return _reject(f"美股可买股数 {raw_shares} 不足 1 股，预算 {budget:.2f}")

    order_side: OrderSide = "BUY" if target_dir > 0 else "SELL_SHORT"
    return RiskDecision(
        status="APPROVED",
        side=order_side,
        qty=qty,
        reason="通过风控校验",
        notional=round(qty * proposal.price, 4),
    )
