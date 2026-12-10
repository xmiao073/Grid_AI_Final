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
Repair uses Executor feedback to regenerate the suffix. The final report
also includes an independently trained no-feedback Repair baseline.

- [Run the pipeline, obtain assets, and reproduce the comparison](docs/PIPELINE_RUNBOOK.md)
- [Recovered data inventory, checksums, and protected storage locations](docs/DATA_MIGRATION_INVENTORY.md)
- [Archived experiment results and migration acceptance](results/FINAL_PIPELINE_RESULTS.md)
- [Member B training handoff and original data provenance](docs/member_b_v9_handoff/README.md)

From the repository root, install the test dependencies and run the suite:

```bash
python -m pip install pytest==8.4.2 PyYAML==6.0.3
python -m pytest -q
```
