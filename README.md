# database-vectorized-distinct-spill-validator

向量化 `DISTINCT` 溢写（spill）状态机与 worker 重启恢复规划器，Python 3.8.2 实现，仅使用标准库。

## 解决的问题

向量化 DISTINCT 在内存中维护哈希集合；超过内存预算后把当前去重结果按批次写成 spill run，并在 seal 后向 manifest 写入提交记录。某 worker 重启后，恢复逻辑把**已提交的 spill**、**失败 attempt 遗留的未提交 run**、**重复 attempt 的同序号 run** 以及**重叠的重放批次**混在一起，且没有跨片段的全局去重边界，导致查询输出重复值；尾部撕裂、空 run/空批次还会让恢复边界判断出错。

本仓库把这条链路建成一个**确定性的状态机 + 恢复规划器**：输入批次、向量、哈希、spill run、worker、manifest 和重启事件，输出：

- `duplicate_values`：错误混跑路径下会重复输出的值及其全部来源段；
- `valid_runs` / `excluded_runs`：每个 run 的完整性/提交/attempt 判定，以及每个逻辑 run_key 选举出的唯一权威 run；
- `recompute_ranges`：未被权威 run 持久覆盖、需要在新 attempt 上重算的连续批次区间；
- `mergeable_values` / `corrected_values`：权威 run 的全局合并集，以及“合并 + 重算”后的正确 DISTINCT 结果；
- `recovery_order`：10 步有序恢复流程（核对 manifest → 冻结失败 attempt → 校验 → 选举 → 截断/隔离尾部 → 全局哈希合并 → 计算区间 → 重放 → 输出 → 发布）。

## 重要边界：不执行真实查询

本项目是**内存中的模型与校验/规划工具**：

- 不连接数据库或任何查询引擎，不执行 SQL、向量化 DISTINCT 或真实算子；
- 不创建、读取或删除真实 spill 文件，`SpillRun`/`RunFragment` 都是普通数据对象；
- CRC32/ FNV 校验和只是对这些内存结构的模拟完整性校验，用于复现尾部损坏检测；
- `python demo.py` 只运行内置的三个确定性场景并打印规划报告。

## 运行方式

要求 Python 3.8.2 及以上（代码按 3.8 语法编写，未使用 3.9+ 专有语法），无第三方依赖。

```bash
# 在仓库根目录运行全部单元测试（题目指定命令）
python -m unittest

# 等价的显式发现方式，带详细用例名
python -m unittest discover -s tests -v

# 运行三个内置场景（spill 中断 / 重复合并 / 空批次）并打印中文报告
python demo.py
```

## 目录结构

```
distinct_recovery/
  model.py          # Row/Batch/RunFragment/SpillRun/ManifestEntry/
                    # WorkerAttempt/RestartEvent/RecoveryInput；确定性哈希与 CRC32
  hashset.py        # 哈希桶 + 值相等比较的碰撞安全 DISTINCT 集合
  state_machine.py  # DISTINCT 状态机：批次处理、预算溢写、seal/commit、故障注入
  planner.py        # RecoveryPlanner：校验、分类、选举、重复值、重算区间、恢复顺序
  report.py         # 中文文本报告渲染
  scenarios.py      # 三个端到端场景构造器（demo 与测试共用）
tests/
  test_hashset.py       # 去重与哈希碰撞
  test_state_machine.py # 预算溢写、中断、尾部撕裂、seal 后崩溃、空批次
  test_planner.py       # 分类/ salvage / 重复 attempt 选举 / 区间 / JSON / 顺序
  test_scenarios.py     # 题目要求的三类场景端到端断言
demo.py             # 运行内置场景并输出报告
```

## 核心规则

- **提交屏障**：以 manifest 中 `committed=True` 的记录为准；无提交记录的 run（含已 seal 但 commit 前崩溃、写中途中断）一律不进入合并集，其覆盖批次进入重算。
- **尾部损坏**：逐 fragment 重算 CRC32，定位第一个校验失败位置；已提交 run 保留此前全部校验通过的前缀（`committed_salvaged_tail`），损坏片段对应批次重算；未提交 run 整体隔离。
- **重复 attempt**：逻辑键 `(query_id, partition_id, run_seq)` 相同的多个 run 分组，按“完好已提交 > 已提交空 run > 可 salvage 尾部”排序，再以完好 fragment 数、行数、`commit_seq` 决胜，选举唯一权威 run；落选的可用 run 标记为 `duplicate_attempt_superseded`。相同 `run_id` 的重复产物单独告警并只保留首条。
- **空 run / 空批次**：空批次产生 0 行 fragment（仍记录 `batch_id` 覆盖关系）；0 行且已提交的 run 判定 `committed_empty`，计入有效 run 但不贡献值；0 行且未提交判定 `empty_uncommitted` 并跳过，不会导致崩溃或虚假重复。
- **重复值检测**：模拟错误恢复策略——磁盘上每个 run 作为独立输出段、重启事件的 `replay_batch_ids`（或失败 run 覆盖范围）作为重放段，段内去重、段间不去重；同一值出现在 ≥2 个段即列入 `duplicate_values` 并附来源。`duplicate_extra_rows = naive_output_rows - naive_union_value_count`。
- **正确恢复**：所有权威 run 的可用 fragment 与重算区间批次喂入**同一个**碰撞安全哈希集合，得到 `corrected_values`；该结果等价于对全部输入批次做一次全局 DISTINCT。

## 快速使用

```python
from distinct_recovery import (
    RecoveryInput, plan_recovery, render_text,
    build_duplicate_merge_scenario,
)

# 方式一：直接使用内置场景
report = plan_recovery(build_duplicate_merge_scenario())
print(render_text(report))
print(report.to_json())

# 方式二：用自己的批次/run/manifest/重启事件组装输入
# inp = RecoveryInput(
#     query_id="q1",
#     batches=[...],          # List[Batch]，Batch 由 make_batch(id, values, hashes=...) 构造
#     runs=[...],             # List[SpillRun]，可用 DistinctStateMachine 生成或手工构造
#     manifest=[...],         # List[ManifestEntry]
#     workers=[...],          # List[WorkerAttempt]
#     restarts=[...],         # List[RestartEvent]
#     buggy_replay_batch_ids=None,  # 可选：显式指定错误重放范围
# )
# report = plan_recovery(inp)
```

用状态机复现一次“溢写中断”：

```python
from distinct_recovery import DistinctStateMachine, make_batch

machine = DistinctStateMachine("q", 0, "w1", "a1", budget_rows=64)
machine.process_batch(make_batch(0, [(1,), (2,)]))
machine.spill()                       # 干净溢写 + manifest 提交
machine.process_batch(make_batch(1, [(3,)]))
interrupted = machine.spill(tail_torn=True)   # 尾部撕裂，run 标记 INTERRUPTED
```

## 测试覆盖

共 37 个 `unittest` 用例，在系统 Python 3.14 与独立 CPython 3.8.20 下均全部通过：

- **spill 中断**：预算触发提交溢写、写中途 `fail_after_fragments`、`tail_torn` 校验和失配、seal 与 commit 之间崩溃保留密封态、失败后拒绝继续处理；场景级断言损坏 run 分类为 `interrupted_tail_damaged`、重算区间 `batch#3..5`、校正输出覆盖全部 9 个值、恢复顺序包含截断步骤。
- **重复合并**：两个同 `run_key` 的已提交 run 只选举一个权威、另一个标记 `duplicate_attempt_superseded`，且同 key 下完好 run 优先于可 salvage 尾部 run（有回归测试）；端到端场景复现“已提交新 attempt + 未提交旧 attempt + 重叠 replay”，检出 5 个重复值、每个 3 个来源、10 个多余输出行，校正结果为 6 个全局去重值。
- **空批次/空 run**：4 个空批次、已提交空 run（`committed_empty`）、死 attempt 的空 run（`empty_uncommitted`）均被正确分类，无重复值、无重算区间、JSON 与文本渲染正常。
- 另有哈希碰撞安全、连续区间合并、孤立/重复 manifest 与 run_id 告警、报告 JSON 契约、恢复步骤顺序与依赖顺序等测试。

## 兼容性说明

代码仅使用 Python 标准库（`dataclasses`、`enum`、`json`、`zlib`、`typing`），类型注解使用 `typing` 中的 `List/Dict/Tuple/Optional/Sequence`，未使用 PEP 604 `X | Y`、`match` 语句、`dataclass(slots=...)` 等 3.10+ 特性，可在 Python 3.8.2 运行。
