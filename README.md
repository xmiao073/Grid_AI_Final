# Grid AI Final

Collaborative final project repository for the grid path-planning system.

## Collaboration

- `main` is the stable integration branch.
- Members work on dedicated feature branches and merge through pull requests.
- Do not commit model weights, protected evaluation data, or blind-test labels unless the team explicitly approves their release.

## Current preparation

Blind Test v1 preparation is being developed on a dedicated Member A branch. The evaluation dataset and its seed must remain outside this public repository until the blind evaluation is complete.

## Final pipeline

Generator v9 proposes a path, TextVerifierV9 (Member B) diagnoses it, and
Repair uses feedback-selected resume states to regenerate a suffix. The
primary feedback ablation now holds the candidate rows, Repair V6 checkpoint,
Trace prompt, beam width, decoding protocol, and final Executor fixed across
No-feedback, Self-feedback, and Executor-feedback. The repository also retains
the independently trained no-feedback baseline as a historical system-level
comparison, not as the controlled feedback ablation.

- [Run the pipeline, obtain assets, and reproduce the comparison](docs/PIPELINE_RUNBOOK.md)
- [Recovered data inventory, checksums, and protected storage locations](docs/DATA_MIGRATION_INVENTORY.md)
- [Download the included Git LFS runtime checkpoints](docs/MODEL_ASSETS.md)
- [Final results, controlled V6 ablation, and migration acceptance](results/FINAL_PIPELINE_RESULTS.md)
- [Controlled V6 feedback-ablation report and interpretation](results/fair_v6_feedback_ablation/README.md)
- [Member B training handoff and original data provenance](docs/member_b_v9_handoff/README.md)
- [Migration completion checklist and materials needed from original members](docs/MIGRATION_COMPLETION_CHECKLIST.md)

From the repository root, install the test dependencies and run the suite:

```bash
python -m pip install pytest==8.4.2 PyYAML==6.0.3
python -m pytest -q
```
