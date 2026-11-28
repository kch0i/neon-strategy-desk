"""One research cycle: independent agents, one backtest, one seven-gate filter."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from neon_desk.agents import (
    AGENTS,
    agent_public,
    format_params,
    proposals_from_model_params,
    propose_agent_task,
)
from neon_desk.config import (
    DISCLAIMER,
    GATE_NAMES,
    GATE_ORDER,
    HANDOFF_NOTE,
    METHOD_NOTE,
    CostModel,
    GateThresholds,
    gate_rule,
)
from neon_desk.data import MIN_BARS, Market
from neon_desk.gates import evaluate_strategy
from neon_desk.llm import ModelClient, ModelError
from neon_desk.stats import downsample


def _num(value: float, digits: int = 6) -> float:
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return round(number, digits)


def _dedupe(proposals: list[dict]) -> tuple[list[dict], int]:
    seen: set[tuple] = set()
    kept: list[dict] = []
    dropped = 0
    for item in proposals:
        key = (item["agent_id"], item["symbol"], format_params(item["params"]))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(item)
    return kept, dropped


def collect_proposals(
    markets: list[Market],
    *,
    seed: int,
    thresholds: GateThresholds,
    costs: CostModel,
    jobs: int,
    long_only: bool = False,
) -> tuple[list[dict], int]:
    tasks = []
    for index, agent in enumerate(AGENTS):
        tasks.append(
            {
                "agent_id": agent.id,
                "markets": markets,
                "seed": int(seed) * 1000 + index * 17 + 3,
                "thresholds": thresholds,
                "costs": costs,
                "long_only": long_only,
            }
        )
    workers = 1
    if jobs <= 1:
        batches = [propose_agent_task(task) for task in tasks]
    else:
        workers = max(1, min(int(jobs), len(tasks), os.cpu_count() or 1))
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            batches = list(pool.map(propose_agent_task, tasks))
    ordered = [item for batch in batches for item in batch]
    return ordered, workers


def _trial_row(proposal: dict, evaluation) -> dict:
    flags = evaluation.as_flags()
    return {
        "strategy_id": proposal["strategy_id"],
        "name": proposal["name"],
        "agent_id": proposal["agent_id"],
        "agent_name": proposal["agent_name"],
        "agent_english": proposal["agent_english"],
        "family": proposal.get("family", ""),
        "symbol": proposal["symbol"],
        "market": proposal.get("market", "US"),
        "timeframe": proposal.get("timeframe", "1d"),
        "origin": proposal["origin"],
        "params": proposal["params"],
        "params_text": format_params(proposal["params"]),
        "note": proposal.get("note") or "",
        "passed": evaluation.passed,
        "failed_gate": evaluation.failed_gate,
        "failed_gate_name": None if evaluation.failed_gate is None else GATE_NAMES[evaluation.failed_gate],
        "gates_passed": sum(1 for flag in flags.values() if flag),
        "gates": flags,
        "trades": evaluation.trades,
        "is_sharpe": _num(evaluation.is_sharpe, 4),
        "oos_sharpe": _num(evaluation.oos_sharpe, 4),
        "max_drawdown": _num(evaluation.max_drawdown, 4),
        "walk_forward": _num(evaluation.walk_forward, 4),
        "worst_fold_sharpe": _num(evaluation.worst_fold_sharpe, 4),
        "cost_stress_sharpe": _num(evaluation.cost_stress_sharpe, 4),
        "deflated_sharpe": _num(evaluation.deflated_sharpe, 4),
        "_equity": evaluation.equity,
        "_folds": evaluation.fold_sharpes,
    }


def _public_trial(row: dict, *, rich: bool) -> dict:
    public = {key: value for key, value in row.items() if not key.startswith("_")}
    if rich:
        public["equity_spark"] = downsample(row["_equity"], 48)
        public["fold_sharpes"] = [_num(value, 4) for value in row["_folds"]]
        public["handoff"] = HANDOFF_NOTE
    return public


def _near_miss(rows: list[dict]) -> dict | None:
    failed = [row for row in rows if not row["passed"]]
    if not failed:
        return None
    failed.sort(
        key=lambda row: (row["gates_passed"], row["deflated_sharpe"], row["is_sharpe"]),
        reverse=True,
    )
    chosen = _public_trial(failed[0], rich=True)
    chosen["handoff"] = "这一条没有通过全部关卡，不会交给人工。"
    return chosen


def empty_snapshot() -> dict:
    thresholds = GateThresholds()
    return {
        "schema": 1,
        "empty": True,
        "demo": True,
        "label": "演示",
        "disclaimer": DISCLAIMER,
        "banner": "还没有研究结果。下面是七个智能体和七道关卡，运行演示周期后才会出现数字。",
        "method_note": METHOD_NOTE,
        "how_to": "python -m neon_desk run --demo",
        "n_trials": 0,
        "survivors": [],
        "near_miss": None,
        "trials": [],
        "universe": [],
        "agents": [agent_public(agent) for agent in AGENTS],
        "funnel": [
            {
                "id": gate_id,
                "name": GATE_NAMES[gate_id],
                "rule": gate_rule(gate_id, thresholds),
                "remaining": 0,
                "dropped": 0,
            }
            for gate_id in GATE_ORDER
        ],
        "first_fail_counts": {gate_id: 0 for gate_id in GATE_ORDER},
        "model": {"enabled": False, "name": None, "notes": []},
    }


def run_cycle(
    markets: list[Market],
    *,
    seed: int = 7,
    thresholds: GateThresholds | None = None,
    costs: CostModel | None = None,
    jobs: int = 1,
    model_client: ModelClient | None = None,
    demo: bool = False,
    long_only: bool = False,
) -> dict:
    if not markets:
        raise ValueError("没有可研究的行情")
    for market in markets:
        if len(market.close) < MIN_BARS:
            raise ValueError(f"{market.symbol} 只有 {len(market.close)} 根，至少需要 {MIN_BARS} 根")
    thresholds = thresholds or GateThresholds()
    costs = costs or CostModel()
    if jobs < 1:
        raise ValueError("jobs 至少为 1")

    started = time.perf_counter()
    notes: list[str] = []
    proposals, workers = collect_proposals(
        markets,
        seed=seed,
        thresholds=thresholds,
        costs=costs,
        jobs=jobs,
        long_only=long_only,
    )
    if model_client is not None:
        for agent in AGENTS:
            if agent.id == "evolver":
                continue
            try:
                param_sets, model_notes = model_client.propose(agent)
            except ModelError as exc:
                notes.append(f"{agent.name} 没有用上模型：{exc}")
                continue
            notes.extend(f"{agent.name}：{line}" for line in model_notes)
            extra, extra_notes = proposals_from_model_params(agent, markets, param_sets, thresholds)
            notes.extend(extra_notes)
            proposals.extend(extra)
            if not param_sets:
                notes.append(f"{agent.name} 的模型响应里没有可用参数，这一轮只保留内置网格。")

    proposals, dropped = _dedupe(proposals)
    if dropped:
        notes.append(f"有 {dropped} 组参数与已有试验完全相同，已合并，不重复计入 N。")
    if not proposals:
        raise ValueError("这一轮没有产生任何可回测的参数")

    n_trials = len(proposals)
    rows = []
    for proposal in proposals:
        evaluation = evaluate_strategy(
            next(market.close for market in markets if market.symbol == proposal["symbol"]),
            proposal["positions"],
            warmup=int(proposal["warmup"]),
            thresholds=thresholds,
            costs=costs,
            n_trials=n_trials,
            long_only=long_only,
        )
        rows.append(_trial_row(proposal, evaluation))

    remaining = list(rows)
    funnel = []
    for gate_id in GATE_ORDER:
        dropped_rows = [row for row in remaining if not row["gates"][gate_id]]
        remaining = [row for row in remaining if row["gates"][gate_id]]
        funnel.append(
            {
                "id": gate_id,
                "name": GATE_NAMES[gate_id],
                "rule": gate_rule(gate_id, thresholds),
                "remaining": len(remaining),
                "dropped": len(dropped_rows),
            }
        )

    first_fail = {gate_id: 0 for gate_id in GATE_ORDER}
    for row in rows:
        if row["failed_gate"]:
            first_fail[row["failed_gate"]] += 1

    survivors = [_public_trial(row, rich=True) for row in rows if row["passed"]]
    survivors.sort(key=lambda row: (row["deflated_sharpe"], row["oos_sharpe"]), reverse=True)
    agents = []
    for agent in AGENTS:
        owned = [row for row in rows if row["agent_id"] == agent.id]
        agents.append(
            agent_public(
                agent,
                proposed=len(owned),
                passed=sum(1 for row in owned if row["passed"]),
                status="completed",
            )
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "demo" if demo else "run"
    banner = (
        "演示 · 下面的数字来自合成行情上的这一次回测，不是实盘，也不是历史业绩。"
        if demo
        else "本地研究 · 下面的数字来自你提供的行情上的这一次回测，不是实盘业绩，也不构成投资建议。"
    )
    report = {
        "schema": 1,
        "empty": False,
        "demo": bool(demo),
        "label": "演示" if demo else "本地研究",
        "disclaimer": DISCLAIMER,
        "banner": banner,
        "method_note": METHOD_NOTE,
        "cycle_id": f"{prefix}-{stamp}-s{seed}",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(seed),
        "jobs_requested": int(jobs),
        "workers": workers,
        "long_only": bool(long_only),
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "n_trials": n_trials,
        "n_survivors": len(survivors),
        "costs": costs.to_dict(),
        "thresholds": thresholds.to_dict(),
        "model": {
            "enabled": model_client is not None,
            "name": None if model_client is None else model_client.model,
            "notes": notes,
        },
        "universe": [
            {
                "symbol": market.symbol,
                "title": market.title,
                "market": market.market,
                "timeframe": market.timeframe,
                "source": market.source,
                "source_label": "合成演示" if market.source == "synthetic-demo" else "本地文件",
                "note": market.note,
                "last": _num(market.last, 4),
                "change": _num(market.change, 6),
                "bars": int(len(market.close)),
                "spark": market.spark(),
            }
            for market in markets
        ],
        "agents": agents,
        "funnel": funnel,
        "first_fail_counts": first_fail,
        "trials": [_public_trial(row, rich=False) for row in rows],
        "survivors": survivors,
        "near_miss": _near_miss(rows),
        "notes": notes,
    }
    return report


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    raise TypeError(f"无法写入 JSON：{type(value)!r}")


def write_report(report: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    cycle = out / str(report["cycle_id"])
    cycle.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=_json_default)
    target = cycle / "report.json"
    temporary = cycle / "report.json.tmp"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(target)
    latest = out / "latest.json"
    latest_tmp = out / "latest.json.tmp"
    latest_tmp.write_text(text, encoding="utf-8")
    latest_tmp.replace(latest)
    return latest


def format_summary(report: dict) -> str:
    lines = [
        f"Neon Strategy Desk · {report['label']}",
        report["banner"],
        f"试验 {report['n_trials']} 组，交给人工 {report['n_survivors']} 组，N = {report['n_trials']}。",
        f"用时 {report['elapsed_sec']} 秒，进程数 {report['workers']}。",
    ]
    for stage in report["funnel"]:
        lines.append(f"  {stage['name']}：还剩 {stage['remaining']}（这一关挡下 {stage['dropped']}）")
    if report["survivors"]:
        lines.append("交给人工：")
        for row in report["survivors"]:
            lines.append(
                f"  {row['agent_name']} {row['name']} {row['symbol']} "
                f"样本内 {row['is_sharpe']:.2f} 样本外 {row['oos_sharpe']:.2f} "
                f"回撤 {row['max_drawdown']:.1%} 紧缩夏普 {row['deflated_sharpe']:.2%}"
            )
    else:
        lines.append("这一轮没有策略通过全部七道关卡。这是过滤器的正常结果。")
        near = report.get("near_miss")
        if near:
            lines.append(
                "最接近但未通过："
                f"{near['agent_name']} {near['name']} {near['symbol']}，"
                f"挡在{near.get('failed_gate_name') or '某一关'}。"
            )
    for note in report.get("notes") or []:
        lines.append(f"注：{note}")
    lines.append(report["disclaimer"])
    return "\n".join(lines)
