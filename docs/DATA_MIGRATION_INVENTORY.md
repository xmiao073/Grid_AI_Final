# Recovered data inventory

This inventory records the data recovered from the original AIAA4051 project
storage for `Grid_AI_Final`. Public training/development material and
non-example manifests are versioned here. Frozen evaluation JSONL files stay
in authorized storage; this repository records only their counts, digests,
and locations.

## Generator Dev100

| Repository file | Rows | SHA-256 |
| --- | ---: | --- |
| `artifacts/generation_trace_v9/data/transformed_dev.jsonl` | 100 | `3d143c9e07f1d680f7ae343c174f43dbaee4de1cb88670b5a5b7fd62fb047d82` |

Authorized CUDA copy:
`/data/liqingyang/project6_verify_20261123/artifacts/generation_trace_v9/data/transformed_dev.jsonl`.

## Frozen Repair and Generation tests

These JSONL files are intentionally **not committed** to the public repository.

| Protected file | Rows | SHA-256 |
| --- | ---: | --- |
| `repair_id_test.jsonl` | 162 | `283bde1bc2cdb1005f32a1929607e1f7051ff56fc61e9d0dabeab0d26e6734c8` |
| `repair_ood_test.jsonl` | 162 | `3c44fc60da1c8fae58294e958d5dcb1abde81a307196d9dae537720ab38d068d` |
| `generation_id_test.jsonl` | 162 | `295145cf0c082b8e34cefde5d3b272cdcfefbc3335ee6380e326c183f0176f72` |

Authorized CUDA root:
`/data/liqingyang/project6_verify_20261123/data/part1/`.
The public metadata copy is `data/part1/manifest.json`.

## Repair training material

There are two related but different row-count statements. They must not be
interchanged:

- The Repair data budget contains 1,000 materialized Train views: 500
  Executor-feedback and 500 no-feedback rows. Dev contains 50 unique
  candidates materialized into 100 paired views. These files and their
  construction metadata are under `data/repair_feedback_localized_v4/`.
- The actual Resume Trace Repair v6 checkpoint input contains 500 Train rows
  and 49 model-call Dev rows. One additional Dev candidate is an
  already-at-goal terminal case handled deterministically, giving 50 Dev
  candidates in total. These exact checkpoint inputs are under
  `data/repair_v6_resume/`.

| Exact Resume v6 input | Rows | SHA-256 |
| --- | ---: | --- |
| `data/repair_v6_resume/repair_train.jsonl` | 500 | `2969b9e6d82aad8857f021b702e09d62852689cdc612c6114cd703f0f2914415` |
| `data/repair_v6_resume/repair_dev.jsonl` | 49 | `9678792b8e71f12d1de0fd80dcda259439d0cbddc96423dc949d91cf58fbafc9` |

The source data, manifests, and construction script are all versioned:

- `data/repair_feedback_localized_v4/manifest.json`
- `data/repair_v6_resume/manifest.json`
- `scripts/build_repair_v6_resume_data.py`

Authorized CUDA root:
`/data/liqingyang/project6_repair_v6_20261201/data/`.

## PPNL environment split manifests

| Manifest | Samples | Environments | SHA-256 |
| --- | ---: | ---: | --- |
| `data/manifests/train.json` | 17,510 | 572 | `01ddffcc595c686a4005e80fc3f96eec612c23c18d547a9570005026ac924dc6` |
| `data/manifests/dev.json` | 2,517 | 82 | `626d2c07ae8de4e08e3be28d1194c73f72f1ad7b54eb42ca7aad5aaed2f2c12d` |
| `data/manifests/heldout_test.json` | 4,989 | 163 | `3d681fe11745e10b9883c10d735951418a4c60d634f7c9259b9af6a3154cae63` |

The environment lists are disjoint. The frozen dataset record is
`data/manifests/frozen_dataset_20261116.json`; its recorded source commit is
`5fd0376fc50ae9860bc986085165ebac5675fd44`. The raw held-out examples remain
protected and are not included.

Authorized CUDA root:
`/data/liqingyang/project6_repair_v6_20261201/data/manifests/`.

## Verification

Run the repository validator from the repository root:

```bash
python scripts/validate_data_migration.py
```

The validator checks every public file above and fails if any of the three
protected test JSONL files appears in the repository tree.
