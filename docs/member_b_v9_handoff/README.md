# Project 6 Member B 交接

最终 Pipeline 为 Generator v9 + Text Verifier v9 + Repair v6（Executor-feedback）。B 提供前两段的 checkpoint、训练依据和实跑记录。模型路径、数据哈希和解码设置以 [V6 锁定配置](../../configs/pipeline_v6_posthoc_locked.json) 为准。

## 权重和校验

- Generator v9 `checkpoint-final`，HPC 作业 `853633`，Dev 选定第 3 轮，输出为 `trace_only`，greedy 解码，最多生成 128 个 token。
- [Text Verifier v9 坐标判断](../../external/flan-t5-base)，原始 `google/flan-t5-base`，revision `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`，固定阈值 `-0.2637810707092285`。[上游快照](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2) · [Apache 2.0 许可](../../external/flan-t5-base/LICENSE)
- Text Verifier v9 动作判断使用 Verifier v7 `checkpoint-best`，HPC 作业 `909760`，选定第 2 轮，同时加载 `model.safetensors` 与 `step_head.safetensors`。Text Verifier v9 组合这两条判断路径。

权重路径和完整 checkpoint 的使用方式见[运行指南](../PIPELINE_RUNBOOK.md)。原始 `SHA256SUMS` 的路径相对于源仓库根目录。目标仓库可独立校验随附的四份原始日志。

```bash
awk '$2 ~ /^docs\// {print}' docs/member_b_v9_handoff/SHA256SUMS | sha256sum -c -
```

## 训练记录

两次训练报告均记录 NVIDIA H100 80GB HBM3、PyTorch `2.9.1+cu128`、Transformers `4.57.6`、BF16 和 seed 42。GPU 驱动和 Python 版本以原作业记录为准。

- Generator 训练了 3 轮、750 步，使用 Train2000 和 Dev100。[训练报告](../../results/generation_trace_v9/run_report.json) · [结构化训练日志](../../results/generation_trace_v9/train_log.json) · [Slurm 输出](logs/gen_trace_853633.out) · [Slurm stderr](logs/gen_trace_853633.err)
- Verifier 动作模型使用 Train1000 和 Dev50，总共训练 3 轮，第 2 轮入选。训练与 Dev 的数据 SHA-256 与 Slurm 输出一致。[训练报告](../../results/generator_v9_verifier_text_v9_dev100/movement_training_report.json) · [Slurm 输出](logs/verify_text_909760.out) · [Slurm stderr（空文件）](logs/verify_text_909760.err)

### 本次原始材料补充

[原始数据、完整映射、目录结构和模型来源](DATA_PROVENANCE.md)已补齐。运行 `python scripts/verifier_training/verify_provenance.py` 校验本次交付。

### TextVerifierV9 训练复现

授权服务器中的 B 交接归档已找到以下原件。用归档中的构建器重新构建后，Train、Dev 和 manifest 均与归档逐字节一致，两个数据哈希与作业 `909760` 一致。

- Train1000 `verification_train.jsonl`，预期 SHA-256 为 `5342ace986f44a589e518cd8893febb82b1050e3fb7fc9ab1e4e29b5ec4e1bfd`；
- Dev50 `verification_dev.jsonl`，预期 SHA-256 为 `24bdb1f3f4b26849aea5fa61313c3f07774471f09ce22154d9d43165ed45d07e`；
- `obstacle_pairs_v5` 的[原始构建脚本](../../scripts/verifier_training/build_pairs.py)和[数据校验模块](../../scripts/verifier_training/step_data.py)；
- 从校验通过的 Train 导出 150 对 ID 映射，其中 110 对来自 `v9_train_mined`，40 对来自 `controlled_counterexample`。映射 SHA-256 为 `e01347b181d96a7375383d7e97fedb2554ee4794d9f5ac89d12c8388ec9d9bad`。

训练原件、held-out 排除输入和 ID 映射均由团队授权存储提供。构建器需在完整交接目录运行，目录中已有 `inputs/data`、`environment_splits.json`、`archive_hard.jsonl` 和 `archive_natural.jsonl`。在授权环境中运行 `python build_pairs.py --source inputs/data --output /path/to/fresh-output`。本次核对了数据重建，模型复训仍需在授权环境运行归档的 `run.py`。

## Flan-T5-base 选型

历史架构对照把 Flan-T5 设为 base 规格，以便和普通 T5-base 做同规模档位的比较。原 Train2000 / Dev20 对照记录为 Flan-T5-base `7/20`。同设置下普通 T5-base 和 T5-small 的实跑报告未找到，因此可核验的架构对照记录限于该 Flan 结果。最终 Generator v9 从锁定的 Flan-T5-base 快照初始化，使用 Dev 选出的第 3 轮 checkpoint。它在另一套 Dev100 上的本地路径诊断为 `66/100`。[Generator v9 训练说明](../../generation_trace_v9/README.md) · [Flan-T5-base 快照清单](../../external/flan-t5-base/model_manifest.json)

## 真实权重运行检查

本地 CPU 使用 PyTorch `2.6.0+cpu` 和 Transformers `4.57.6`，对 3 条固定 Dev 样本真实运行 Generator → Verifier。3 条 Generator 输出均可解析，Verifier 放行 2 条合法路径并拦下第 2 步撞障碍的候选。3 条 Generator 和 Verifier 输出与归档一致。该记录覆盖 B 的两段模型。三段联调由团队接入 Repair v6 后单独留档。[运行报告](dev_smoke/report.json) · [逐条记录](dev_smoke/records.jsonl) · [运行指南](../PIPELINE_RUNBOOK.md)

锁定的 ID/OOD 结果属于 `posthoc_exposed_test`。B 交接 smoke 使用 Dev 样本。[最终流水线评估记录](../../results/FINAL_PIPELINE_RESULTS.md)
