# Repair V6 reproduction and evidence

Both final Repair checkpoints and the original independent no-feedback
evaluation and training records are available on the authorized CUDA
project storage. Ask a project maintainer for SSH access and the storage
root, then substitute that root for `$ASSETS` below. Run the evaluation
commands in the [pipeline runbook](PIPELINE_RUNBOOK.md) inside that environment.

## Independent Repair V6 no-feedback

The original run root is
`$ASSETS/AIAA4051/v6_matched_20261205.JXSzTV`. Within that run root, set
`NF_RUN=repo/results/repair_v6_independent_no_feedback`. The paths below
are relative to the run root.

| Asset | Relative path | Verified SHA-256 |
| --- | --- | --- |
| Frozen ID records, 162 rows | `$NF_RUN/frozen_id/records.jsonl` | `fb27e32568f78e2587f3aa5df4aa02d09a35de9b11be1799209719d9d0ad8f3a` |
| Frozen OOD records, 162 rows | `$NF_RUN/frozen_ood/records.jsonl` | `fa21725270c9126a3028e67ef5b0c36cb8b6ebfd58506cd289212dbb2109630b` |
| Actual weights | `$NF_RUN/training/checkpoint-final/model.safetensors` | `fb2467ad8b3a6a41ddea0c9845e5cad4951421be6f43962b7dc79f15f99c5d48` |
| Original training console log | `run-independent-no-feedback.log` | `36c3a1a11769747a6f1571756795c02cebf59e723b34f3ff84e563749b160b58` |
| Training report | `$NF_RUN/training/run_report.json` | `f244d19934866c7e94be2f1b35a5ee41ea9f852fce2c0a89b56069cb098618e6` |
| Structured training log | `$NF_RUN/training/train_log.json` | `6edc546f1faca9fcbfb257fff82291e3b056842ad27680df900c7c847ac6f299` |
| Serialized trainer arguments | `$NF_RUN/training/checkpoint-final/training_args.bin` | `fb65ba81639aceb6bd54d6422ed235f081cc5bf6e4a69fd4849e21d88e5f1d49` |
| Prepared Train, 500 rows | `$NF_RUN/data/repair_train.jsonl` | `7a3dc6f20de07a3e850ed7cee19c100db648e80049e96ac8f04312590f7c2a83` |
| Prepared Dev, 50 rows | `$NF_RUN/data/repair_dev.jsonl` | `f7f1146dcd6591e2ba595da0ebdbba75c169bdec67a01722c33543587b565a03` |

Pass the **complete** `training/checkpoint-final/` directory to the
independent evaluator. Each frozen split also has a sibling `report.json`
with the evaluated input and checkpoint hashes. Counting
`final_result.success` in the verified records gives **122/162 on ID and
122/162 on OOD**, matching the
[published summary](../results/repair_v6_independent_no_feedback_report.json).
The per-example records, training data, logs and checkpoints are supplied
through authorized storage.

The training report records initialization from Generator v9
(`bbf45876009d69b0907a36066ae55404496f34455175f18c3ae934df49aafaf9`),
seed 42, three epochs and 375 optimizer steps, Adafactor at `5e-5`, batch
size 1, gradient accumulation 4, BF16 and gradient checkpointing. The
original `training_args.bin` and `run_report.json` preserve the run's
trainer arguments and settings. The frozen independent evaluator uses
four beams and at most 128 new tokens.

## Resume Trace Repair V6 Executor-feedback

The original run root is `$ASSETS/project6_repair_v6_20261201`. Use
`results/repair_v6_resume/checkpoint-final/` below that root as the full
checkpoint. Its actual `model.safetensors` SHA-256 is
`aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea`,
matching the [final locked config](../configs/pipeline_v6_posthoc_locked.json).

The same-day `docs/REPAIR_V6_RUNBOOK.md` section “CUDA results,
2026-12-01” records an **A6000 server**, **PyTorch 2.6.0+cu124**
(CUDA 12.4 build), **Transformers 4.57.6**, 294.81 s of training, and the
same model hash. The original trainer logging directory includes
`Dec01_12-53-08_A6000x8`, and the checkpoint's `config.json` records
`transformers_version: 4.57.6`.

| Evidence beneath `results/repair_v6_resume/` | Verified SHA-256 |
| --- | --- |
| `run_report.json` | `14d462c1017d8ac21312f5c0f8244ca90f7604f17ebef754adcedf17ca6f2316` |
| `train_log.json` | `81f4db7217da8cb2b5c35db6133413a4d17baf28f2a282586d16fe3d7a921896` |
| `checkpoint-final/config.json` | `401a1a67a1f9b44e555dc7ac27b77452ac9c5f6974da8ba0e4cc352a48449b2c` |
| `checkpoint-final/training_args.bin` | `4e239a7ec05e852f3e8bd5a7c0f74087f28599e9daee6a525e28de7098da5e2f` |

The original job's stdout/stderr and complete environment snapshot have
not been located in this archive. The trainer directory provides a
hostname clue. The job's GPU allocation count, NVIDIA driver version and
system CUDA Toolkit version remain unverified.
