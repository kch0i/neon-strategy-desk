"""Thresholds, costs, and the words the desk is willing to say about itself."""

from __future__ import annotations

from dataclasses import asdict, dataclass

DISCLAIMER = (
    "这是本地量化研究工具，不是投资建议，不会自动下单，也不承诺收益。"
    "演示行情是合成数据。报告和看板上的数字只属于这一次回测，不是实盘业绩，"
    "也不是任何人的历史收入。"
)

METHOD_NOTE = (
    "信号在当根收盘形成，从下一根收盘价开始计入收益；最后一根信号没有下一根，不成交。"
    "换手按固定基点扣手续费和滑点，不是订单簿成交。"
    "做空只是研究假设。定参只用样本内，样本外只负责验收。"
)

HANDOFF_NOTE = (
    "七道关卡都过了，可以交给人工继续看。"
    "请换你自己的数据、更长的样本和真实交易成本再核对。"
    "本工具不会下单，这也不构成投资建议。"
)


@dataclass(frozen=True)
class CostModel:
    fee_bps: float = 5.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("手续费和滑点不能是负数")

    def one_way_rate(self, multiple: float = 1.0) -> float:
        if multiple < 0:
            raise ValueError("成本倍数不能是负数")
        return multiple * (self.fee_bps + self.slippage_bps) / 10_000.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


HK_DEFAULT_FEE_BPS = 14.0

BARS_PER_DAY_TABLE: dict[str, dict[str, int]] = {
    "US": {"1d": 1, "60m": 7, "15m": 26, "5m": 78},
    "HK": {"1d": 1, "60m": 6, "15m": 22, "5m": 66},
}


def periods_per_year_for(market: str, timeframe: str) -> int:
    """按市场分段 K 线根数表换算年化期数（用于夏普年化）。"""
    mkt = market.strip().upper()
    tf = timeframe.strip().lower()
    if mkt not in BARS_PER_DAY_TABLE:
        raise ValueError(f"不支持的市场 {market!r}，可选 US / HK")
    if tf not in BARS_PER_DAY_TABLE[mkt]:
        raise ValueError(f"不支持的周期 {timeframe!r}，可选 1d / 60m / 15m / 5m")
    return 252 * BARS_PER_DAY_TABLE[mkt][tf]


@dataclass(frozen=True)
class GateThresholds:
    """A strategy is handed to a human only when every gate passes."""

    min_trades: int = 20
    min_is_sharpe: float = 0.50
    min_oos_sharpe: float = 0.20
    max_drawdown: float = 0.30
    walk_forward_folds: int = 5
    min_positive_fold_frac: float = 0.60
    min_worst_fold_sharpe: float = -0.50
    cost_multiple: float = 2.0
    min_cost_stress_sharpe: float = 0.0
    min_deflated_sharpe: float = 0.95
    is_fraction: float = 0.70
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        if self.min_trades < 1:
            raise ValueError("最少成交笔数至少为 1")
        if not 0 < self.max_drawdown <= 1:
            raise ValueError("最大回撤上限需要在 (0, 1] 内")
        if not 0.5 <= self.is_fraction <= 0.9:
            raise ValueError("样本内比例需要在 0.5 到 0.9 之间")
        if self.walk_forward_folds < 2:
            raise ValueError("走步窗口至少 2 个")
        if self.cost_multiple < 1:
            raise ValueError("成本压力倍数至少为 1")
        if not 0 < self.min_deflated_sharpe < 1:
            raise ValueError("紧缩夏普概率阈值需要在 (0, 1) 内")
        if self.periods_per_year < 2:
            raise ValueError("每年期数至少为 2")

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


GATE_ORDER: tuple[str, ...] = (
    "min_trades",
    "is_sharpe",
    "oos_sharpe",
    "max_drawdown",
    "walk_forward",
    "cost_stress",
    "deflated_sharpe",
)

GATE_NAMES: dict[str, str] = {
    "min_trades": "成交笔数",
    "is_sharpe": "样本内夏普",
    "oos_sharpe": "样本外夏普",
    "max_drawdown": "最大回撤",
    "walk_forward": "走步稳定",
    "cost_stress": "两倍成本",
    "deflated_sharpe": "紧缩夏普",
}


def gate_rule(gate_id: str, thresholds: GateThresholds) -> str:
    """Human-readable rule using the thresholds actually used for this run."""
    t = thresholds
    rules = {
        "min_trades": (
            f"全样本开仓次数不少于 {t.min_trades}"
            "（由空仓进场，或由多翻空、由空翻多；最后一根未成交的信号不算）"
        ),
        "is_sharpe": (
            f"前 {t.is_fraction:.0%} 样本的年化夏普不低于 {t.min_is_sharpe:.2f}"
        ),
        "oos_sharpe": (
            f"后 {1 - t.is_fraction:.0%} 样本的年化夏普不低于 {t.min_oos_sharpe:.2f}，"
            "这段不参与定参"
        ),
        "max_drawdown": f"全样本净值最大回撤不超过 {t.max_drawdown:.0%}",
        "walk_forward": (
            f"整段切成 {t.walk_forward_folds} 个连续窗口，至少 "
            f"{t.min_positive_fold_frac:.0%} 的窗口年化夏普为正，"
            f"且最差窗口不低于 {t.min_worst_fold_sharpe:.2f}。"
            "窗口内不再重新拟合"
        ),
        "cost_stress": (
            f"手续费和滑点同时乘以 {t.cost_multiple:.0f} 后，"
            f"样本外年化夏普仍不低于 {t.min_cost_stress_sharpe:.2f}"
        ),
        "deflated_sharpe": (
            "Deflated Sharpe（Bailey 与 López de Prado，2014）概率不低于 "
            f"{t.min_deflated_sharpe:.0%}。"
            "N 等于这一轮真实回测过的参数组数量，用来惩罚反复试参数撞上的运气"
        ),
    }
    try:
        return rules[gate_id]
    except KeyError as exc:
        raise KeyError(f"未知关卡 {gate_id}") from exc
