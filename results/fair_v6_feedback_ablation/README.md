# Fair V6 feedback ablation

## Experimental control

All three conditions use the same Resume Repair V6 checkpoint
(`aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea`),
the same 162 ID and 162 OOD candidate rows, the same Trace prompt contract,
beam width 4, deterministic decoding, and the same symbolic executor.

- **No-feedback:** resume from the original start (`step = 0`), preserve no
  prefix, and expose no diagnosis to the model.
- **Self-feedback:** use the archived Text Verifier diagnosis to choose the
  resume step and preserved prefix.
- **Executor-feedback:** use the symbolic Executor diagnosis to choose the
  resume step and preserved prefix.

The only treatment is the feedback-selected resume state plus the existing
error-aware first-action filter for collision/out-of-bounds diagnoses.

## Results

| Condition | ID single-error | OOD double-error |
| --- | ---: | ---: |
| No-feedback | 132/162 (**81.5%**) | 132/162 (**81.5%**) |
| Self-feedback | 139/162 (**85.8%**) | 146/162 (**90.1%**) |
| Executor-feedback | 148/162 (**91.4%**) | 152/162 (**93.8%**) |

The paired ID/OOD rows share the same base grids. Because the No-feedback
control starts at the original start and does not consume the corrupted
candidate, it produces identical plans on the paired ID and OOD rows; this is
expected, not a duplicated evaluation bug.

## Paired exact McNemar tests

| Comparison | ID p-value | OOD p-value |
| --- | ---: | ---: |
| No-feedback vs Self-feedback | 0.2649 | 0.00936 |
| No-feedback vs Executor-feedback | 0.000855 | 0.00001097 |
| Self-feedback vs Executor-feedback | 0.003906 | 0.03125 |

At the conventional 0.05 level, Executor-feedback is significantly better
than No-feedback and Self-feedback on both splits. Self-feedback is better
than No-feedback on OOD, but the ID difference is not statistically
significant.

## Reproduction audit

- The Repair V6 Train/Dev environments and base samples have zero overlap with
  the 162 held-out ID/OOD environments and base samples.
- All 324 No-feedback prompts were checked: none contains candidate-path or
  feedback text, and every control uses `step = 0` with no failure reason.
- Executor-feedback reproduced the archived repaired plans exactly.
- Self-feedback reproduced all archived success/failure outcomes; one repaired
  plan differed while retaining the same outcome, consistent with CPU
  float32 versus the archived CUDA/BF16 execution.
- The run took 531.4 seconds on CPU and produced 963 actual Repair calls.
  Seven Self-feedback rows did not call the model because the learned verifier
  did not reject the candidate or the diagnosed resume state was already the
  goal; two Executor-feedback rows were also already at the goal.

## Interpretation boundary

This is a clean inference-time ablation of feedback localization for one fixed
V6 model. It does **not** establish the effect of feedback under balanced
multi-condition training, because the checkpoint was originally trained on
Executor-localized resume states. The test rows are also previously exposed
post-hoc test data, not a new blind test.

Machine-readable aggregate results are in `report.json`; all paired outputs
and prompts remain on authorized project storage. They are intentionally not
published here because they expose protected test rows. The public report pins
their aggregate output hash for audit.

## Reproduce on authorized storage

Set `ARCHIVE` to the approved source-run root containing the archived ID/OOD
records and `REPAIR` to the complete Repair V6 checkpoint directory:

```bash
python scripts/run_fair_v6_feedback_ablation.py \
  --id-archive "$ARCHIVE/results/pipeline_v6_live_id/records.jsonl" \
  --ood-archive "$ARCHIVE/results/pipeline_v6_live_ood/records.jsonl" \
  --checkpoint "$REPAIR" \
  --output "$RUNS/fair-v6-feedback-ablation" \
  --device cuda:0 \
  --batch-size 24 \
  --beams 4
```

The published run used CPU float32 because MPS was unavailable in the local
managed environment. Self- and Executor-feedback reproduced the archived
success counts exactly; rerunning on CUDA may change a decoded plan without
changing the aggregate outcome, as already observed for one Self-feedback row.
