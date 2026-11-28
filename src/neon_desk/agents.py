"""Seven research agents.

Each agent emits a pre-registered parameter grid, except the evolver, which
mutates its own rule and keeps the next generation by in-sample Sharpe only.
Out-of-sample prices are never used to choose a parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neon_desk.backtest import run_backtest
from neon_desk.config import CostModel, GateThresholds
from neon_desk.data import Market
from neon_desk.gates import split_index
from neon_desk.signals import ParamError, build_positions, validate_params
from neon_desk.stats import annualized_sharpe


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    english: str
    family: str
    blurb: str
    grid: tuple[dict, ...] = ()


AGENTS: tuple[AgentSpec, ...] = (
    AgentSpec(
        id="momentum_hunter",
        name="动量猎手",
        english="momentum hunter",
        family="momentum",
        blurb="过去一段时间的涨跌越过阈值，才顺着那个方向持有。",
        grid=(
            {"lookback": 15, "threshold": 0.0},
            {"lookback": 30, "threshold": 0.0},
        ),
    ),
    AgentSpec(
        id="mean_reversion_sniper",
        name="均值回归狙击",
        english="mean reversion sniper",
        family="mean_reversion",
        blurb="价格相对滚动均值偏离太远时，反向持有，靠近均值就退出。",
        grid=(
            {"window": 20, "entry": 1.2, "exit": 0.3},
            {"window": 40, "entry": 1.5, "exit": 0.4},
        ),
    ),
    AgentSpec(
        id="volatility_breakout",
        name="波动率突破",
        english="volatility breakout",
        family="volatility_breakout",
        blurb="收盘冲出波动通道就顺着突破方向持有，回到中轴则退出。",
        grid=(
            {"window": 20, "k": 1.5},
            {"window": 40, "k": 2.0},
        ),
    ),
    AgentSpec(
        id="fair_value_arb",
        name="公允价值套利",
        english="fair value arb",
        family="fair_value",
        blurb="把慢速均线当作研究用的公允价值，偏离过大时做回归。不连接交易所，也不是跨市场搬砖。",
        grid=(
            {"span": 40, "entry": 0.02, "exit": 0.005},
            {"span": 80, "entry": 0.03, "exit": 0.008},
        ),
    ),
    AgentSpec(
        id="regime_switcher",
        name="状态切换",
        english="regime switcher",
        family="regime",
        blurb="波动高于自身中位数时用动量，否则用均值回归。",
        grid=(
            {
                "mom_lookback": 20,
                "mom_threshold": 0.0,
                "mr_window": 20,
                "mr_entry": 1.2,
                "mr_exit": 0.3,
                "vol_window": 20,
                "med_window": 60,
            },
        ),
    ),
    AgentSpec(
        id="seasonality_miner",
        name="季节性挖掘",
        english="seasonality miner",
        family="seasonality",
        blurb="只在样本内估计星期效应，再把同一张星期表原样拿到样本外。",
        grid=({"min_tstat": 1.0},),
    ),
    AgentSpec(
        id="evolver",
        name="自我进化",
        english="evolver",
        family="evolver",
        blurb="从一组规则出发，突变风格、窗口、阈值和最短持仓，只按样本内夏普留下下一代。",
    ),
)

_BY_ID = {agent.id: agent for agent in AGENTS}


def get_agent(agent_id: str) -> AgentSpec:
    try:
        return _BY_ID[agent_id]
    except KeyError as exc:
        raise KeyError(f"未知智能体 {agent_id}") from exc


def format_params(params: dict) -> str:
    parts = []
    for key in sorted(params):
        value = params[key]
        if isinstance(value, float):
            parts.append(f"{key}={value:.4g}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _proposal_name(agent: AgentSpec, params: dict, timeframe: str = "1d") -> str:
    unit = "日" if timeframe == "1d" else f"根({timeframe})"
    if agent.family == "momentum":
        return f"动量·{params['lookback']}{unit}"
    if agent.family == "mean_reversion":
        return f"均值回归·{params['window']}{unit}"
    if agent.family == "volatility_breakout":
        return f"波动突破·{params['window']}{unit}·{params['k']:g}倍"
    if agent.family == "fair_value":
        return f"公允价值·{params['span']}{unit}"
    if agent.family == "regime":
        return f"状态切换·波动{params['vol_window']}"
    if agent.family == "seasonality":
        return f"星期效应·t{params['min_tstat']:g}"
    style = "动量" if params.get("style") == "momentum" else "回归"
    return f"进化·{style}·{params['lookback']}{unit}"


def _strategy_id(agent: AgentSpec, symbol: str, params: dict) -> str:
    slug = format_params(params).replace(" ", "").replace(",", "_")
    return f"{agent.id}__{symbol}__{slug}"


def build_proposal(
    agent: AgentSpec,
    market: Market,
    params: dict,
    *,
    is_end: int,
    origin: str,
    note: str = "",
) -> dict:
    cleaned = validate_params(agent.family, params)
    positions, warmup = build_positions(
        agent.family,
        market.close,
        cleaned,
        weekdays=market.weekdays,
        is_end=is_end,
    )
    return {
        "strategy_id": _strategy_id(agent, market.symbol, cleaned),
        "name": _proposal_name(agent, cleaned, market.timeframe),
        "agent_id": agent.id,
        "agent_name": agent.name,
        "agent_english": agent.english,
        "symbol": market.symbol,
        "market": market.market,
        "timeframe": market.timeframe,
        "family": agent.family,
        "params": cleaned,
        "warmup": int(warmup),
        "positions": positions,
        "origin": origin,
        "note": note,
    }


def _grid_proposals(agent: AgentSpec, markets: list[Market], is_end_of) -> list[dict]:
    proposals = []
    for market in markets:
        is_end = is_end_of(market)
        for params in agent.grid:
            proposals.append(
                build_proposal(agent, market, params, is_end=is_end, origin="grid")
            )
    return proposals


def _fitness(
    market: Market,
    params: dict,
    is_end: int,
    costs: CostModel,
    periods_per_year: int,
    *,
    long_only: bool = False,
) -> float:
    positions, warmup = build_positions("evolver", market.close, params)
    result = run_backtest(market.close, positions, costs, long_only=long_only)
    warm = min(int(warmup), is_end)
    # Slice stops before is_end, so prices on and after is_end cannot change this number.
    return annualized_sharpe(result.net_returns[warm:is_end], periods_per_year)


def random_genome(rng: np.random.Generator) -> dict:
    style = "momentum" if float(rng.random()) < 0.5 else "reversion"
    lookback = int(rng.integers(10, 41))
    hold = int(rng.integers(1, 8))
    if style == "momentum":
        entry = float(rng.uniform(0.0, 0.04))
        exit_level = float(rng.uniform(0.0, entry)) if entry > 0 else 0.0
    else:
        entry = float(rng.uniform(0.9, 2.2))
        exit_level = float(rng.uniform(0.15, max(0.16, entry * 0.55)))
    return validate_params(
        "evolver",
        {"style": style, "lookback": lookback, "entry": entry, "exit": exit_level, "hold": hold},
    )


def mutate_genome(parent: dict, rng: np.random.Generator) -> dict:
    """Mutate the rule itself: style can flip, not only a numeric knob."""
    style = str(parent["style"])
    flipped = False
    if float(rng.random()) < 0.30:
        style = "reversion" if style == "momentum" else "momentum"
        flipped = True
    lookback = int(np.clip(int(parent["lookback"]) + int(rng.integers(-6, 7)), 8, 90))
    hold = int(np.clip(int(parent["hold"]) + int(rng.integers(-2, 3)), 1, 20))
    if flipped:
        if style == "momentum":
            entry = 0.01
            exit_level = 0.0
        else:
            entry = 1.4
            exit_level = 0.4
    elif style == "momentum":
        entry = float(np.clip(float(parent["entry"]) + float(rng.normal(0.0, 0.008)), 0.0, 0.08))
        exit_level = float(np.clip(float(parent["exit"]) + float(rng.normal(0.0, 0.005)), 0.0, entry))
    else:
        entry = float(np.clip(float(parent["entry"]) * float(np.exp(rng.normal(0.0, 0.12))), 0.5, 3.5))
        exit_level = float(np.clip(float(parent["exit"]) * float(np.exp(rng.normal(0.0, 0.12))), 0.0, entry - 0.05))
    return validate_params(
        "evolver",
        {"style": style, "lookback": lookback, "entry": entry, "exit": exit_level, "hold": hold},
    )


def breed(population: list[dict], scores: dict[tuple, float], rng: np.random.Generator) -> list[dict]:
    """Keep the in-sample winner unchanged, then add two mutated children."""
    ranked = sorted(population, key=lambda genome: scores[_key(genome)], reverse=True)
    elite = dict(ranked[0])
    parent_b = ranked[min(1, len(ranked) - 1)]
    return [elite, mutate_genome(elite, rng), mutate_genome(parent_b, rng)]


def _key(params: dict) -> tuple:
    cleaned = validate_params("evolver", params)
    return (
        cleaned["style"],
        int(cleaned["lookback"]),
        round(float(cleaned["entry"]), 6),
        round(float(cleaned["exit"]), 6),
        int(cleaned["hold"]),
    )


def _evolver_proposals(
    agent: AgentSpec,
    markets: list[Market],
    rng: np.random.Generator,
    thresholds: GateThresholds,
    costs: CostModel,
    *,
    long_only: bool = False,
) -> list[dict]:
    # The evolver studies the two series that actually have a planted structure.
    # Noise and the seasonal series are still covered by the other agents.
    chosen = [market for market in markets if market.symbol in {"DEMO-TREND", "DEMO-RANGE"}]
    if not chosen:
        chosen = list(markets)
    proposals: list[dict] = []
    for market in chosen:
        is_end = split_index(len(market.close), thresholds.is_fraction)
        population = [
            validate_params(
                "evolver",
                {"style": "momentum", "lookback": 20, "entry": 0.0, "exit": 0.0, "hold": 1},
            ),
            validate_params(
                "evolver",
                {"style": "reversion", "lookback": 20, "entry": 1.3, "exit": 0.4, "hold": 3},
            ),
            random_genome(rng),
        ]
        seen: set[tuple] = set()
        scores: dict[tuple, float] = {}
        for generation in range(2):
            for genome in population:
                key = _key(genome)
                if key in seen:
                    continue
                seen.add(key)
                score = _fitness(
                    market,
                    genome,
                    is_end,
                    costs,
                    thresholds.periods_per_year,
                    long_only=long_only,
                )
                scores[key] = score
                style_note = "动量规则" if genome["style"] == "momentum" else "回归规则"
                proposals.append(
                    build_proposal(
                        agent,
                        market,
                        genome,
                        is_end=is_end,
                        origin="evolver",
                        note=f"第 {generation} 代，{style_note}，样本内夏普 {score:.2f}（只用于挑选下一代）",
                    )
                )
            if generation == 0:
                population = breed(population, scores, rng)
    return proposals


def propose_agent(
    agent_id: str,
    markets: list[Market],
    seed: int,
    thresholds: GateThresholds,
    costs: CostModel,
    *,
    long_only: bool = False,
) -> list[dict]:
    agent = get_agent(agent_id)
    stream = next(index for index, spec in enumerate(AGENTS, start=1) if spec.id == agent_id)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), stream]))

    def is_end_of(market: Market) -> int:
        return split_index(len(market.close), thresholds.is_fraction)

    if agent.id == "evolver":
        return _evolver_proposals(agent, markets, rng, thresholds, costs, long_only=long_only)
    return _grid_proposals(agent, markets, is_end_of)


def propose_agent_task(task: dict) -> list[dict]:
    """Process-pool entry point. The task dict is the whole job."""
    return propose_agent(
        task["agent_id"],
        task["markets"],
        int(task["seed"]),
        task["thresholds"],
        task["costs"],
        long_only=bool(task.get("long_only", False)),
    )


def agent_public(agent: AgentSpec, *, proposed: int = 0, passed: int = 0, status: str = "idle") -> dict:
    return {
        "id": agent.id,
        "name": agent.name,
        "english": agent.english,
        "family": agent.family,
        "blurb": agent.blurb,
        "proposed": proposed,
        "passed": passed,
        "status": status,
    }


def model_schema_hint(agent: AgentSpec) -> str:
    hints = {
        "momentum": '{"lookback": 5到120的整数, "threshold": 0到0.25}',
        "mean_reversion": '{"window": 5到120的整数, "entry": 0.5到3.5, "exit": 0到1.5且小于entry}',
        "volatility_breakout": '{"window": 5到120的整数, "k": 0.5到4}',
        "fair_value": '{"span": 5到200的整数, "entry": 0.002到0.2, "exit": 0到0.1且小于entry}',
        "regime": (
            '{"mom_lookback": 整数, "mom_threshold": 数字, "mr_window": 整数, '
            '"mr_entry": 数字, "mr_exit": 数字, "vol_window": 整数, "med_window": 整数}'
        ),
        "seasonality": '{"min_tstat": 0到5}',
    }
    return hints[agent.family]


def proposals_from_model_params(
    agent: AgentSpec,
    markets: list[Market],
    param_sets: list[dict],
    thresholds: GateThresholds,
) -> tuple[list[dict], list[str]]:
    """Turn model JSON into proposals. Invalid rows are skipped, never executed as code."""
    proposals: list[dict] = []
    notes: list[str] = []
    for raw in param_sets:
        try:
            cleaned = validate_params(agent.family, raw)
        except ParamError as exc:
            notes.append(f"{agent.name} 有一组参数被拒绝：{exc}")
            continue
        for market in markets:
            try:
                proposals.append(
                    build_proposal(
                        agent,
                        market,
                        cleaned,
                        is_end=split_index(len(market.close), thresholds.is_fraction),
                        origin="model",
                        note="参数来自模型，已经过范围检查，仍须通过七道关卡。",
                    )
                )
            except (ParamError, ValueError) as exc:
                notes.append(f"{agent.name} / {market.symbol} 无法生成信号：{exc}")
    return proposals, notes
