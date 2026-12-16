# Generation 基线模型对比

2026 年 11 月 17 日的 Part 1 CUDA 实验在同一组数据上比较了 T5-small 和 BART-base。两组均使用 1,000 条训练样本和 20 条 Dev 样本，在 NVIDIA RTX A6000 上训练 3 轮，随机种子为 42，评估使用贪心解码。冻结的 ID 测试集含 162 条样本。 [原始实验记录](https://github.com/qingyangli310/AIAA4051_project/blob/cc9e477f6b7b45d7ebb279add9a0a162ce93873d/results/part1_cuda_20261117.md)

| 基线模型 | Dev 路径成功 | Dev 路径可行 | ID Test 路径成功 |
| --- | ---: | ---: | ---: |
| T5-small (`google-t5/t5-small`) | 0/20 (0%) | 0/20 (0%) | 0/162 (0%) |
| BART-base (`facebook/bart-base`) | 1/20 (5%) | 12/20 (60%) | 2/162 (1.23%) |

早期 Part 1 根据 Dev 路径成功率选了 BART-base。两者在这次实验中的路径成功率都很低。实验所用的共享训练脚本可通过 `--model t5-small` 或 `--model bart-base` 切换模型。 [原始训练脚本](https://github.com/qingyangli310/AIAA4051_project/blob/93d260d0dae66253ddfe7c08a7644bdf8258c72e/scripts/train_part1.py)

## 最终流水线使用的模型

最终 Generator v9 使用 Flan-T5-base。历史 Train2000 / Dev20 实验成功 7/20。Generator v9 在另一套 Dev100 上的路径诊断成功 66/100。同一 Train2000 / Dev20 设置下，交接文档未找到普通 T5 的实跑报告。 [Flan-T5-base 选型与训练记录](../../docs/member_b_v9_handoff/README.md#flan-t5-base-选型)
