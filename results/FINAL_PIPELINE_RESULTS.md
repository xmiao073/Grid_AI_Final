# Final pipeline results

## Controlled same-checkpoint feedback ablation, 2026-12-09

This is the main comparison to use when discussing the inference-time effect
of feedback localization. Every condition uses the same 162 ID and 162 OOD
candidate rows, Resume Repair V6 checkpoint, Trace prompt, beam width 4,
deterministic decoding, and symbolic Executor. No-feedback starts from step 0
with no diagnosis and no preserved prefix; Self-feedback and
Executor-feedback select a resume state using predicted or verified feedback.

| Condition | ID single-error | OOD double-error |
| --- | ---: | ---: |
| No-feedback | 132/162 (**81.5%**) | 132/162 (**81.5%**) |
| Self-feedback | 139/162 (**85.8%**) | 146/162 (**90.1%**) |
| Executor-feedback | 148/162 (**91.4%**) | 152/162 (**93.8%**) |

| Paired exact McNemar comparison | ID p-value | OOD p-value |
| --- | ---: | ---: |
| No-feedback vs Self-feedback | 0.2649 | 0.00936 |
| No-feedback vs Executor-feedback | 0.000855 | 0.00001097 |
| Self-feedback vs Executor-feedback | 0.003906 | 0.03125 |

The controlled result supports the claim that verified Executor localization
improves this fixed V6 checkpoint over step-0 No-feedback on both splits.
Self-feedback improves OOD over No-feedback, while its ID difference is not
statistically significant at 0.05. This isolates an inference-time operating
condition, not a balanced-training effect: the checkpoint was trained on
Executor-localized resume states. The rows have zero environment/base-sample
overlap with Repair V6 Train/Dev, but they are previously exposed post-hoc
test data rather than a new blind test.

See the [full controlled report](fair_v6_feedback_ablation/README.md) and its
[machine-readable aggregate](fair_v6_feedback_ablation/report.json). Protected
paired records and prompts remain on authorized storage and are not published.
The independent 122/162 baseline below is retained for historical system-level
comparison; it should not be presented as the controlled causal ablation.

## Migration acceptance, 2026-12-08

Fresh inference ran on an NVIDIA RTX A6000 with PyTorch 2.6.0+cu124 and
Transformers 4.57.6. The repository test suite passed 102 tests. See the
[runbook](../docs/PIPELINE_RUNBOOK.md) for commands and external asset locations.

| Run | Completed | Success | Repair attempts | Recovered |
| --- | ---: | ---: | ---: | ---: |
| Executor-feedback Dev smoke | 3/3 | 3/3 | 1 | 1 |
| Independent no-feedback Dev100 | 100/100 | 78/100 | 34 | 12 |
| Independent no-feedback frozen ID single-error | 162/162 | 122/162 | 162 | 122 |
| Independent no-feedback frozen OOD double-error | 162/162 | 122/162 | 162 | 122 |

Executor smoke had zero row errors. The two frozen independent runs use the
same previously exposed candidates as the archived comparison. The complete
reports and example-level outputs are in the authorized run directory
`AIAA4051/grid-final-acceptance.5jl819`.

| Verified run asset | SHA-256 |
| --- | --- |
| Executor smoke locked config | `c211e162f22bb4bb7505b8b55738cbf191a81f8573b3fd41688ae9606f68f551` |
| Generator Dev100 source for the first three smoke rows | `3d143c9e07f1d680f7ae343c174f43dbaee4de1cb88670b5a5b7fd62fb047d82` |
| Generator v9 | `bbf45876009d69b0907a36066ae55404496f34455175f18c3ae934df49aafaf9` |
| Verifier v7 encoder | `70d2bc4aa8ae9296bf7a019fc26a8e176afc0b3f04a1e936f4d4d13dbeb582c2` |
| Verifier v7 step head | `73587dccdb34b1eddf49c51b5f7cc92d0888a862035139f6357f528886d90c35` |
| Original Flan-T5-base | `1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8` |
| Repair v6 Executor-feedback | `aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea` |
| Independent Repair v6 no-feedback | `fb2467ad8b3a6a41ddea0c9845e5cad4951421be6f43962b7dc79f15f99c5d48` |
| Independent evaluation entry point | `82255a84500b8509d5fa5e29fdeb4311ccaf848150ca7833699c367861d83cf5` |
| Independent Dev100 candidate archive | `56257ce4a3ceb97c19418ea48706f8a364cb5d3817e1c219a1aa76de5a24b310` |
| Frozen Repair ID, 162 rows | `283bde1bc2cdb1005f32a1929607e1f7051ff56fc61e9d0dabeab0d26e6734c8` |
| Frozen Repair OOD, 162 rows | `3c44fc60da1c8fae58294e958d5dcb1abde81a307196d9dae537720ab38d068d` |
| Generation held-out input, 162 rows, asset check only | `295145cf0c082b8e34cefde5d3b272cdcfefbc3335ee6380e326c183f0176f72` |

## Archived system-level comparison

| Frozen candidate set | Direct candidate | Self-feedback | Executor-feedback | Independent V6 no-feedback |
| --- | ---: | ---: | ---: | ---: |
| [ID single-error](pipeline_v6_live_id/report.json) | 0/162 | 139/162 | 148/162 | 122/162 |
| [OOD double-error](pipeline_v6_live_ood/report.json) | 0/162 | 146/162 | 152/162 | 122/162 |

The Direct scores in the table are for intentionally corrupted input
candidates. The [live held-out generation archive](pipeline_v6_live_generation/report.json)
starts from Generator output and reports Direct 123/162, Self-feedback 147/162
and Executor-feedback 153/162. All three live archives report
`posthoc_exposed_test` and retain V4 no-feedback metrics from the December 1
run. See the [independent V6 baseline archive](repair_v6_independent_no_feedback_report.json)
for the separate final comparison and the
[original Member C smoke](repair_v6_resume/executor_smoke_20261206.json)
for the handoff evidence.

The source archive also reports a shuffled-feedback Dev100 diagnostic
(Executor-feedback 92/100, shuffled 77/100); see the
[source Repair runbook](https://github.com/qingyangli310/AIAA4051_project/blob/9bbd721e5bd5794eabe443d7331174447eee02e4/docs/REPAIR_V6_RUNBOOK.md).
