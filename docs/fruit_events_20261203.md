# 209 条逐颗细标注检查与事件数据准备

2026-12-03。仅整理数据，没有加载模型权重、启动训练、调用云 API 或连接机器人。

## 检查结果

从标注工作区中按 `/subtask-roi/` 的 normal 数据筛选，按 `source_recording_id` 对应原冻结清单。排除 speedup、旧三路副本、历史草稿和历史标注；同一源录像不作为多份独立样本。

| 范围 | 原划分条数 | 本轮处理 |
| --- | ---: | --- |
| train | 151 | 149 条通过细阶段结构检查，2 条单列待处理 |
| val | 21 | 21 条通过检查 |
| historical_test | 12 | 保留，仅检查文件存在与哈希，不导出事件标签或解码视频 |
| blind_test | 20 | 同上 |
| 新增录像 | 5 | observational_holdout，继续留出；此前已做观察性分析，不称为全新盲测 |
| 合计 | 209 | 208 条存在已保存细阶段文件，1 条只有草稿 |

原始冻结清单：`/home/user/vjepa2_training/configs/tomato_expanded204_20261120/dataset.lock.json`。没有重划分，也没有把新增 5 条放入训练或调参。

### 两条单列问题

1. **B/1114_1055_1079_normal，episode 000002**，源 ID `3e30a82ccfce408bb44aba4bf9acdbb7`：normal 工作区条目 `05b7c2cacb4dc0ab3baf3c11` 无 `fine.json`，已有未审核细草稿。需审核保存后重新构建；没有自动把草稿确认为真值。
2. **A/1112_820_1014_normal，episode 000000**，源 ID `b0f7213da83547b99aac45f6438b511e`：条目 `809a76203e630c8b54bfd1ce` 的第二轮最后保留 `harvest_wait`（3204–3630 帧），属于旧格式。此项是与当前导出规则不兼容，不是认定原人工标注错误；暂整条排除，待确认收尾如何迁移。

## 逐颗周期和成功投放事件的区别

已保存细标注中的逐段字段只有范围、动作、文本和 reviewed 等，没有逐颗 `successful`、`outcome`、`delivery_seconds` 和 `completion_seconds`。整条的 `outcome=unknown` 也不能充当每颗结果。

标注分支的 `fine_cycles.parse` 会把成功入盘与盘外掉落都转换为 `harvest` 段；之后范围审核不能自动恢复二者差别。Qwen 原始分析或学习校准候选并非对应这些字段的人工审核记录，不能拿来直接补成真值。

因此本次明确分开：

- **可用的周期交接监督**：同一采摘粗阶段中，相邻两颗之间的人工边界。允许它作为“按人工定义的逐颗交接”监督，不宣称它精确等于松手或成功入盘时刻。
- **待补核的真实事件监督**：每颗实际成功/失败/不确定、完成时刻和可见证据。当前字段保持 null，成功投放 SFT 文件为空。
- 每轮最后一颗的 `end_frame` 绑定粗阶段终点，**不导出为实际投放或内部逐颗交接事件**。
- 未从段内位置猜测“仍持果”“抓空”“遮挡”；这些类别需要实际证据。

## 已生成数据

输出目录：`/home/user/AGENT-development/data/derived/fruit_events_20261203_v1/`，约 3 GB，以磁盘实际结果为准。

| 数据 | train | val |
| --- | ---: | ---: |
| 有效录像 | 149 | 21 |
| 人工逐颗周期索引/待核事件 | 1040 | 144 |
| 内部交接边界 | 742 | 102 |
| 周期交接窗口 | 2226 | 306 |
| 其中含最近交接的窗口 | 742 | 102 |
| 其中不含最近交接的窗口 | 1484 | 204 |
| 成功投放 SFT 样本 | 0 | 0 |

窗口取每个内部边界前 1 秒、后 1 秒及后 2.5 秒的截止点。模型输出最近 2 秒内的人工周期交接及相对截止时间；程序可据此对重叠窗口去重。未输入任何标准答案事件记忆、目标颗数或未来阶段序号。

输入是截至窗口截止时刻最近最多 8 秒的双视角帧序列，使用 cam0（头部）与 cam2（摘果手腕），每路最多 16 帧，时间配对；均匀覆盖首帧至最后可用帧，截止为排他上界，最后一帧为 `cutoff-1`。画面保持原比例，最长边 448，JPEG quality 90。不是持续视频会话或 KV 缓存实现；稀疏画面不能据此保证能观察到短暂释放。

仅使用原始 cam0/cam2，不使用可能依据未来轨迹生成的 interaction ROI。340 份输入视频均与人工标注绑定的 SHA-256 一致；元数据的源 ID、长度、帧率匹配。

主要文件：

- `recordings.audit.jsonl`：209 条录像的状态与划分。
- `recording_issues.jsonl`：2 条待处理记录。
- `split-lock.json`：原划分与新增 5 条留出身份。
- `snapshots/`：有效 train/val 的粗细标注独立快照。
- `train.events.review.jsonl` / `val.events.review.jsonl`：1184 个逐颗范围、原始视频及待补事件字段。
- `train.cycle_handoff.materialized.jsonl` / `val.cycle_handoff.materialized.jsonl`：已物化的多图 messages、目标答案、源帧号、图片哈希及事件关联 ID。
- `frames/`：80,316 张唯一双视角源帧。
- `train.delivery_sft.jsonl` / `val.delivery_sft.jsonl`：当前为空，防止误把周期当成功计数真值。
- `preservation.json` / `verification.json`：源标注、旧模型与旧数据清单保留证据及派生数据检查。
- `processor_smoke.json`：本地 Qwen processor 格式实测；32 张图、4867 tokens，未加载权重或做梯度更新。

**当前 materialized messages 是独立的多图数据格式，不能直接交给旧的单视频粗阶段 trainer。** 若先试训周期交接，需适配此格式与交接任务的评分；不能沿用粗阶段准确率充当计数指标。若下一轮目标是成功计数，应先补足事件审核，再从事件时刻生成正负样本。

## 验证与保留

- 15 项针对性测试通过：边界、因果采样、末颗处理、原数据接入和粗阶段损失约束。
- 实际数据验证：80,316 张唯一图片逐一核对 SHA；训练/验证泄漏为 0，未来帧为 0。
- 448 个旧权重、旧配置/数据清单及源标注文件再次核对 SHA，未改变。旧模型目录没有写入。
- 32 条旧测试和新增 5 条没有事件样本导出或视频解码；原测试清单及原有划分不变。
- 结构与哈希检查不等于重新人工观看所有投放，报告不声称 1184 个结果均已核验。

## 重建和检查

从仓库目录运行；输出必须使用不存在的新版本目录：

```bash
.venv/bin/python scripts/prepare_fruit_events.py \
  --workspace /home/user/convert_data_job-worker/outputs/subtasks/batches/sharpa-A-1102-1104/workspace \
  --source-lock /home/user/vjepa2_training/configs/tomato_expanded204_20261120/dataset.lock.json \
  --output /absolute/path/to/new-fruit-events-version \
  --materialize

.venv/bin/python -m unittest tests.test_fruit_events tests.test_data_intake tests.test_coarse_sft -v
```

本轮没有启动新训练。下一步应先确定训练任务：现有数据可支持周期交接试训；成功计数训练仍缺逐颗结果、完成时刻与证据审核。
