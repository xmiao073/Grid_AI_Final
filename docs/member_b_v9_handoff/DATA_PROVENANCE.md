# Job 909760 原始材料补充

原始仓库：https://github.com/qingyangli310/AIAA4051_project
最终仓库：https://github.com/xmiao073/Grid_AI_Final

## 原始数据与映射

[Train1000、Dev50、Manifest、完整映射与 SHA256SUMS](../../data/obstacle_pairs_v5/) 已随本次补充提交。数据来自成员从学校 HPC 下载的 job909760_original_data.tar.gz，保留原始字节，没有重新构建或训练。两个数据哈希与 Job 909760 训练报告一致。

成员在服务器核对的两处原始目录分别为：

```text
/data/user/aiaa4051_098/day14_hpc_v1/verifier_obstacle_pairs_v5_hpc/outputs/obstacle_pairs_v5_891454/data
/data/user/aiaa4051_098/day14_hpc_v1/verifier_text_pairs_v7_hpc/outputs/text_v7_909760/data
```

两处 Train、Dev 和 Manifest 的哈希分别相同。Manifest SHA-256 为 92df82d4712a32486aca906ea38891d1da8c59ab808d32f62465693ec6421ea5。

本次上传的 pair_mapping_150.jsonl 从原始 Train 导出，包含完整网格、候选路径、标签、原撞墙 ID、被替换合法样本 ID 和障碍移动位置，SHA-256 为 e7ef92c8ebe8763c11099550362020c2716efb2c19d6f42847b5c8c9bd0617f6。它与此前记录的精简 pair-id-map.jsonl 格式不同，因此哈希不同；两者不可混用。150 对中 110 对源自 v9_train_mined，40 对源自 controlled_counterexample。

在仓库根目录执行：

```bash
(cd data/obstacle_pairs_v5 && sha256sum -c SHA256SUMS)
python scripts/verifier_training/verify_provenance.py
```

## 代码与运行入口

构建逻辑位于 src/data/obstacle_pairs_v5.py，输入校验逻辑位于 src/data/obstacle_pair_inputs.py。scripts/verifier_training/build_pairs.py 为运行入口。迁移保留原始配对算法、随机种子和序列化方式，只调整模块导入及参考输入位置参数。

重新构建需要 Job 884692 原始混合数据，以及原始 environment_splits.json、archive_hard.jsonl、archive_natural.jsonl。这些额外输入不在本次上传范围内，请从既有授权归档获取；本次交付的原始 Train/Dev 无需重新构建即可使用。

```bash
python scripts/verifier_training/build_pairs.py --source /path/to/job884692/data --reference-dir /path/to/original/reference-inputs --output /path/to/new-output
```

原迁移脚本的 SHA-256：
- `build_pairs.py`: `c4e8b6e6cc346d40f3fc6ae82d69a70eeb95e91022244f4b5fe4797070d7eaa5`
- `step_data.py`: `82bbd533451d8c43f17e070053e58f59f9ef4f9a0d46220fd0dd6b5427bb964e`

## 模型实体与来源

[checkpoint_manifest.json](../../artifacts/member_b_v9/checkpoint_manifest.json) 记录四个必需权重的路径、大小及本机实体校验通过的 SHA-256；它不包含本机绝对路径。Generator 和动作模型的完整 checkpoint 和 tokenizer 目录从原始仓库固定提交的 LFS 或既有授权存储获取；原始 Flan-T5-base 从锁定的 Hugging Face 快照获取；远程 LFS 下载可用性未在本次重新验证。服务器存储路径见[运行指南](../PIPELINE_RUNBOOK.md)。

```bash
git clone --no-checkout https://github.com/qingyangli310/AIAA4051_project.git source-assets
cd source-assets
git lfs install --local
git checkout eb9a3e9fdba5cd4717fd293b9a7386bd183c3fef
git lfs pull --include="artifacts/generation_trace_v9/checkpoint-final/*,artifacts/verifier_v7/checkpoint-best/*" --exclude=""
```

实验日志和训练报告仍分别位于 docs/member_b_v9_handoff/logs/ 和 results/ 原有目录。本次不补充 Trace v1，也不改变最终流水线。

原始 Flan-T5-base 的完整快照：[google/flan-t5-base 固定 revision](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2)。下载 model.safetensors、config 和 tokenizer 文件到运行配置指定目录，并核对清单中的权重哈希。
