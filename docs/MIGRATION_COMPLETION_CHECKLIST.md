# Migration completion checklist

Audit date: 2026-12-10  
Repository: `xmiao073/Grid_AI_Final`

This checklist separates assets already verifiable in this repository from
materials that must be supplied by the original project members. It is not a
request to rerun training or repeat the published experiments.

## 1. Already present and checked in this repository

### Member B / Verifier data

- `data/obstacle_pairs_v5/verification_train.jsonl`: 1,000 rows.
- `data/obstacle_pairs_v5/verification_dev.jsonl`: 50 rows.
- `data/obstacle_pairs_v5/pair_mapping_150.jsonl`: 150 pair mappings.
- `manifest.json` and `SHA256SUMS`.
- The checked-in Train and Dev rows parse successfully; their environment IDs
  and base-sample IDs have zero overlap.
- The 150 pair mappings have unique pair IDs and base-sample IDs and pass the
  checked success/collision label invariants.

The original Member B checkpoint weights are not included as ordinary files
in this repository. Their expected hashes and source locations are recorded
in `artifacts/member_b_v9/checkpoint_manifest.json`.

## 2. Materials requested from the original members

### A. Original PPNL dataset / split owner

Please provide the exact frozen dataset package used by the final project:

1. The exact Train, Dev, and Held-out files used by the final pipeline (or
   approved secure-storage paths if they cannot be committed).
2. A manifest recording the exact row count and SHA-256 for every file.
3. The dataset freeze ID, source dataset/version, preprocessing script or
   commit, random seed, and split-generation arguments.
4. The number of unique environments in each split and an environment-level
   Train/Dev/Held-out overlap audit.
5. The sample/base ID counts and any deduplication or exclusion rules.
6. A clear statement identifying which historical test splits were already
   exposed and which data, if any, remains reserved for a blind evaluation.

The earlier project handoff recorded 17,510 Train rows and 2,517 Dev rows.
Please verify these against the actual frozen files rather than relying on
those summary counts. Supply the Held-out count from the manifest.

**Do not put blind-test labels, protected evaluation rows, or hidden test
answers in this public repository.** If policy requires private storage,
provide a durable approved path and access instructions instead.

### B. Original Repair V6 data / training owner

Please provide the exact inputs that trained the primary Resume Repair V6
checkpoint (SHA-256 recorded in the locked config as
`aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea`):

1. The exact frozen Repair Train and Dev JSONL files, with row counts and
   SHA-256 hashes. The locked experiment config records 1,000 Train and 50
   Dev examples; confirm these counts against the actual files.
2. The manifest, data-builder source code, command-line arguments, seed, and
   all preprocessing/formatting options used to create those files.
3. The environment IDs and base-sample IDs, plus Train/Dev overlap checks.
4. The feedback-source composition and label provenance for each split.
5. The training report/log, best-checkpoint selection rule, and checkpoint
   manifest (all weight/tokenizer/config files and SHA-256 hashes).
6. The complete checkpoint directory or an approved durable storage path with
   access instructions.

Please distinguish the primary Executor-localized Resume Repair V6 checkpoint
from the separately trained independent V6 no-feedback checkpoint. Neither
should be confused with the historical V4 no-feedback checkpoint.

### C. Generator v9 and Verifier v7 model owners

For each model, please provide:

1. The complete inference checkpoint directory, including model weights,
   config, tokenizer, and any custom heads required at runtime.
2. A file manifest with byte sizes and SHA-256 hashes.
3. The exact source commit or training run ID, training report, and the
   authorized storage location.
4. Confirmation that the delivered files reproduce the hashes already
   recorded in the repository's locked config / model manifests.

For Verifier v7, include both the encoder checkpoint and the separate
`step_head.safetensors`. For Generator v9, include its tokenizer and all
files required by `AutoTokenizer` / `AutoModelForSeq2SeqLM`.

The original Flan-T5-base snapshot is pinned to a Hugging Face revision in
the locked config. The team only needs to provide a durable cache path if
the approved execution environment cannot retrieve that exact revision.

## 3. Repository cleanup already applied by this migration PR

- The default locked evaluation command excludes the historical V4
  no-feedback branch.
- Reproducing the historical V4 comparison now requires the explicit
  `--include-historical-v4-no-feedback` flag.
- The controlled same-checkpoint V6 feedback ablation remains the primary
  feedback comparison; its results and protected row-level data are not
  changed by this PR.
- The runbook links back to this checklist and warns against using missing
  Repair training inputs as if they were available locally.

## 4. Acceptance checklist after the materials arrive

- [ ] A, B, and C deliver exact files or approved durable storage locations.
- [ ] Every delivered file has a verified SHA-256 and byte size.
- [ ] Repair Train/Dev counts and split-isolation checks pass.
- [ ] PPNL Train/Dev/Held-out counts and environment-isolation checks pass.
- [ ] All runtime checkpoint directories contain real weight files, not only
      Git LFS pointer text files.
- [ ] Runtime checkpoint hashes match the locked manifests.
- [ ] No blind-test labels or protected row-level evaluation records have
      entered the public repository.
- [ ] The final runbook contains only verified paths and reproduction steps.

