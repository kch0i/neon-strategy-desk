# AutoTrading 研究与模拟盘执行规范

## 1. 角色边界与研究纪律
- `src/neon_desk/` 仅负责本地量化研究与七道关卡筛选，不具备任何下单能力。
- **无来源数字不算数**：所有夏普、回撤、胜率、资金与持仓结论，必须来自真实运行脚本、回测报告（`runs/latest.json`）或 FutuOpenD 实时查询，严禁估算或编造。
- 策略从研究台进入模拟盘必须经过人工审核，并手动写入 `config/approved_strategies.json`；严禁 Agent 自动把研究幸存者写入放行列表。

## 2. 不可越界目录（严禁 Agent 修改）
- `risk/`（纯代码确定性风控墙，零 AI 调用）
- `exec/`（富途模拟盘执行器与安全锁）
- 未经人类明确指令，任何 Agent 不得修改上述两个目录下的逻辑、阈值或账户白名单。

## 3. 实盘物理隔离
- 当前仓库仅允许连接模拟盘（`TrdEnv.SIMULATE`），且账户白名单锁定为：
  - 港股正股模拟盘：`9368829`（`CASH`，仅做多/平仓）
  - 美股正股模拟盘：`10842500`（`MARGIN`）
- 严禁在仓库任何代码中调用 `unlock_trade`、读取实盘交易密码或切换至 `TrdEnv.REAL`。
- 历史 K 线额度上限为 100 只/30天，同步前必须校验 `config/universe.json` 白名单与剩余额度。

## 4. 本地与 VPS 迁移约定
- `FutuOpenD` 连接地址统一通过环境变量 `FUTU_OPEND_HOST`（默认 `127.0.0.1`）与 `FUTU_OPEND_PORT`（默认 `11111`）配置，严禁在代码中硬编码主机、端口或密钥。
- 定时任务统一从 `scripts/jobs/` 入口调度：`sync_data.py`、`run_research.py`、`premarket_check.py`、`intraday_tick.py`。
