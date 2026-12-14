# data-share — 美股股票池月度更新（唯一真源）

本仓每个月产出一份「可扫池」，供 `us-all-scanner` 的六个引擎共用。上游只做两件事：
**过滤口径**（市值 / 股价 / 流动性 / 数据新鲜度）与**数据分发**，不做任何信号。

- 调度：`.github/workflows/update-universe-cache.yml`，`cron: 0 2 1 * *`（每月 1 号 UTC 02:00）+ 手动 `workflow_dispatch`
- 口径：全部在 `config/universe.yaml`，代码里不再硬编码阈值
- 默认：**不含 ETF**（`universe.etf.include: false`）
- 门槛：正股且市值 ≥ 30 亿美元、股价 ≥ 12 美元、30 日均额 ≥ 1500 万美元、最后一根 bar ≤ 7 天

## 流水线

```
prepare   抓 nasdaqlisted.txt / otherlisted.txt
          → parse + is_regular_security（只留普通证券）
          → ETF 按开关处理（默认整段剔除，写入 etf_excluded.txt）
          → round-robin 切成 N 个 shard（默认 4）
shard     (并行) 逐档取 marketCap / price → 市值股价门槛
          → 通过的再做 30 日流动性 / bar 新鲜度 / 最少有效天数
          → 两份逐档留痕：shard_XX_decisions.csv、shard_XX_exclusions.csv
aggregate 汇总 → 手动排除生效 → 缺失两轮确认 → 写 us_symbols.csv 与排除清单
          → 漏斗断言（assert_funnel），对不上就整轮失败，不提交
```

## 产出（`data/universe/`）

| 文件 | 说明 |
|---|---|
| `us_symbols.csv` | **下游唯一该读的文件**：本期可扫池（已过全部门槛、已扣排除） |
| `monthly_excluded_symbols.json` | 逐档剔除明细 + `counts` + `by_reason` |
| `monthly_excluded_symbols.csv` / `.txt` | 同上（表格 / 纯名单） |
| `filter_decisions.csv` | 每档的 `market_cap` / `price` / `status` / `decision`，审计用 |
| `etf_excluded.txt` | 本期被剔掉的 ETF（默认口径下约 5,700 档） |
| `pending_missing.json` | 只缺一轮数据的标的（未确认，不进排除清单） |
| `manifest.json` | 版本戳、阈值、漏斗计数、各文件 sha256 |

## 剔除原因（`reason` 枚举，全部入账）

| reason | 含义 | 是否「差公司」 |
|---|---|---|
| `market_cap_below` | 市值低于门槛 | 是（真小市值） |
| `price_below` | 股价低于门槛 | 是（真低价） |
| `avg_dollar_volume_below_15m` | 30 日均额不足 | 是（真没流动性） |
| `stale_bars` | 最后一根 bar 超过 7 天 | 不一定（停牌/退市） |
| `insufficient_bars` | 窗口内有效 bar < 15 根 | 不一定（新上市/长期停牌） |
| `download_missing_confirmed` | 连续 2 轮取不到 K 线 | 不一定（可能只是限流） |
| `manual_exclusion` | 在 `config/exclude_symbols.txt` | 人为决定，**优先级最高** |
| `quote_missing` | 市值/价格取到空 | **否，是取数问题** |
| `quote_error` | 取数抛异常 | **否，是取数问题** |

`quote_missing` / `quote_error` 不计入「不合格」，它们是质量闸的输入；而且**不会被写成排除**——
取不到行情的档我们连它多大都不知道，一律进 `pending_missing.json` 的 `quote_pending`，下轮重取。

**一个标的在排除清单里只出现一次。** 命中 `manual_exclusion` 的标的会顶掉它原本的流动性行，
也不进 pending（手动排除本来就该立即生效，不必等两轮确认），原 reason 记在 `detail` 里：

```
"symbol": "RUSHB", "reason": "manual_exclusion",
"detail": "in config/exclude_symbols.txt (override: avg_dollar_volume_below_15m)"
```

这条规则不是洁癖：`counts` 是按 reason 分桶求和的，同一档算两遍就会让
`tradeable + excluded + pending == gate_kept` 对不上，整轮月更直接失败。
`run_aggregate` 里另有一道防呆，发现重复行会指名道姓报 `排除清单里同一标的出现多次`。

## 失败即失败（不产出新池子）

以下任一情况，`aggregate` 之前就会 `exit 1`，本轮不更新、不提交：

- 单 shard 取数成功率 < `quality.min_quote_success_rate`（默认 98%）
- 单 shard K 线缺失比例 > `quality.max_missing_ratio`（默认 5%，且样本 ≥ 20 档）
- shard 结果数 ≠ prepare 的 shard 数
- 漏斗断言失败

这是刻意的：宁可这个月不更新，也不要产出一个月莫名少 150 档、却查不出原因的池子。

## 漏斗计数（`manifest.counts`）

```
raw_symbols              原始行（nasdaq + other，去重）
regular_securities       普通证券（is_regular_security 通过）
  ├─ etf_excluded                          ETF 剔除（默认口径）
  └─ market_gate_total = regular - etf_excluded
       ├─ market_gate_kept
       │    ├─ tradeable                    → us_symbols.csv
       │    ├─ avg_dollar_volume_below_15m
       │    ├─ stale_bars
       │    ├─ insufficient_bars
       │    ├─ download_missing_confirmed
       │    ├─ download_missing_pending     （未确认，留在池外，下轮再判）
       │    └─ manual_exclusion
       ├─ market_cap_below
       ├─ price_below
       ├─ quote_missing          ┐ 同一批：不知道市值，进 quote_pending，下轮重取
       └─ quote_error            ┘ （永远不进排除清单）
```

`assert_funnel()` 会逐段核对上面每一条等式，外加一条 `quote_pending == quote_missing + quote_error`：
一旦有人把取不到数的档当排除写进去，断言立刻炸。

## 限流与取数（2026-12-14 加）

Yahoo 的 `fast_info` / `.info` **按 IP 限流**。2026-12-14 那一轮四个 shard 各开 8 并发（32 路同时打），
shard 2/3/4 的取数成功率分别掉到 71.1% / 70.0% / 79.6%，被 98% 质量闸拦下，整轮失败。

三条改动：

1. **降并发**：`quote_concurrency` 8 → 4；workflow `max_parallel` 默认 4 → 2（峰值 8 路）。
2. **指数退避**：`quote_backoff_s: [5, 20, 60]`，并发阶段每轮重试前先等；`quote_retries` 2 → 3。
3. **救援轮**：退避之后还剩一片 `error`，基本就是撞上 IP 级限流窗口，这时加并发只会更糟——
   改成单线程慢速重扫（`quote_rescue_attempts: 2`，`quote_rescue_pause_s: 0.8`）。

`shard_XX_filter.log` 里现在有可读的三段记录：

```
QUOTE_RETRY attempt=1 workers=4 failed=345 sleep=5.3s sample=[...]
QUOTE_RESCUE start failed=345 pause=0.8s attempts=2
QUOTE_RESCUE attempt=1 recovered=345 still_error=0
QUOTE_SUMMARY total=1195 ok=1195 missing=0 error=0 concurrency=4 rescue_attempts=2
```

看 `QUOTE_SUMMARY` 就知道这一轮到底是被限流还是真有死档。

## 本地跑

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_offline.py" -v   # 离线自测，不需要网络
python scripts/update_symbol_universe.py --mode full --workspace-dir .tmp/universe_update
# 冒烟（只跑 200 档）
python scripts/update_symbol_universe.py --mode full --max-symbols 200
```

`--skip-if-fresh-days 25` 是 CI 用的新鲜度跳过；本地调试加 `--force-refresh`。

**依赖别手写**：`requirements.txt` 里 `PyYAML` 是硬依赖（读 `config/universe.yaml` 用）。
2026-12-14 那次事故就是仓里的 requirements 还是老的 `yfinance/pandas/numpy` 三行，
prepare 跑到 `load_config()` 才抛 `ModuleNotFoundError: No module named 'yaml'`，前面全白跑。
现在两处兜住：workflow 装完依赖先跑一步 `Verify runtime deps`（缺了 5 秒内红，报错带版本）；
自测里 `test_requirements_include_pyyaml` / `test_repo_config_parses_with_pyyaml` 也会先炸。

## 下游怎么用

- 只读 `data/universe/us_symbols.csv`（列：`Symbol,yahoo_symbol,name,etf,test_issue,source`）
- 不要读排除清单来做业务判断；它是审计产物
- 池子换月会变，扫描器侧请按 `manifest.updated_at_utc` 记录当期口径，不要写死档数

## 维护注意

- 改门槛只改 `config/universe.yaml`，改完看 `manifest.counts` 漏斗是否合理
- 若某月 `quote_error` 突然升高：先看 `shard_XX_filter.log` 的 `QUOTE_SUMMARY`（是被限流还是真有死档），再决定是否 `--force-refresh` 重跑
- 仓里 `tests/` 若有别的历史用例（本仓没有），CI 只跑 `-p "test_offline.py"`，不要改成全量 discover
- `yfinance` 的字段会变，`requirements.txt` 已锁大版本；升级后先跑离线自测 + 一轮 `--max-symbols 200` 冒烟
