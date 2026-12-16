# Reproduction and measurement scope
2. Verify actual model bytes SHA-256 aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea, training data SHA-256 2969b9e6d82aad8857f021b702e09d62852689cdc612c6114cd703f0f2914415 and validation hash 9678792b8e71f12d1de0fd80dcda259439d0cbddc96423dc949d91cf58fbafc9. Use original tokenizer and encode_rows from scripts/train_part1.py; special tokens included; no truncation. Report sum, mean, median, P95 for input and labels, per epoch and cumulative, and actual collator padding separately.
3. Replay original 162 ID and 162 OOD paired cases using scripts/run_fair_v6_feedback_ablation.py and separately the 162 generator inputs with the locked live runner. Keep beam 4, max 128, deterministic decoding. Do not mix independent baseline. Record token IDs before decoding, exclude decoder-start and padding, count EOS consistently, distinguish selected output and all beam hypotheses. Record skipped cases as zero calls; count physical batch calls separately.
4. Instrument generation and verifier calls and symbolic execution separately. Warm up, synchronize CUDA around measured calls, record allocated/reserved peak memory, batch, dtype, versions and GPU. Separate loading and CPU postprocessing. Measure cached and live feedback separately; do not substitute cached cost for full live cost.
5. Use paired case-level comparisons and bootstrap intervals where possible. Publish aggregate metrics only. Preserve originals. Mark new observations as Newly measured result and decoded-text token counts as retokenized estimates.

## Executed CPU procedure

Use an authorized, private working directory on the archive host. Set S to the final repository scripts directory and D to a fresh private output directory. Resolve the original Generator directory from model_load_source and the base tokenizer at the original local snapshot, or adjust those two local references after checking their identities. Run from the archive root with PyTorch 2.6.0+cu124 and Transformers 4.57.6.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONPATH="$PWD"
python "$S/resource_analysis/check_args.py"
python "$S/run_fair_v6_feedback_ablation.py" --device cpu --batch-size 16 \
  --checkpoint results/repair_v6_resume/checkpoint-final \
  --id-archive results/pipeline_v6_live_id/records.jsonl \
  --ood-archive results/pipeline_v6_live_ood/records.jsonl \
  --output "$D/replay"
python "$S/resource_analysis/audit.py" "$D/out" "$D/replay"
```

Keep replay private. The original CPU batch size was not recorded in the report. The supplementary FP32 run batches conditions together, so its 61 generate calls cannot be attributed exclusively to individual arms. Each attempt is one logical request. Summaries include zero tokens on skips, with prefix and parsed suffix actions averaged over attempts only (zero suffix on parse failure). Percentiles use linear interpolation. Paired intervals resample 162 row indices with replacement 10,000 times within each split, seed 42, using the 2.5th and 97.5th percentiles of the percentage reduction in summed selected text lengths.

For training, the exact serialized input_text and target_text are tokenized without truncation. The raw column excludes EOS. Dynamic collation at batch one adds no padding. Inference inputs include EOS. Output estimates tokenize only selected decoded text without special tokens. This omits EOS and cannot recover original IDs, discarded hypotheses, beam expansion or padded decoder work.

For live Self, reconstruct movement inputs with encode and coordinate requests with trace_checks using archived movement tags. Start with an empty coordinate cache per split, deduplicate pairs in case order and batch misses in groups of up to 24. Each movement call and each coordinate batch counts once. Classifiers emit scores, with no generated text. Input totals exclude padding and decoder start IDs. components.csv gives reconstructed counts and newly measured process CPU milliseconds for one pass of execute_plan over all 162 candidates on AMD EPYC 7543, one warm-up followed by 30 repetitions (sample SD). These times exclude feedback formatting, final scoring and model inference.

CUDA occupancy was inspected. No remaining course allowance was verifiable, so no new GPU work was run. The CUDA instructions above remain prospective. Missing latency and memory entries are unavailable.
