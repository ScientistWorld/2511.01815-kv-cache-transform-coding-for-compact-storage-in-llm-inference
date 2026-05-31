# Design Notes

## Checked

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side. The test script uses `eval/test`, writes `scoring/scores_test.json`, and checks against `scoring/scores_train.json` when present.
- Checked for train/test cross-imports and hardcoded method defaults. The scripts enumerate `checkpoints/*/metrics.json` by default and the evaluators read method-written artifacts rather than importing `method/`.
- Checked `scoring/reference.json` for paper-agreement metrics. The metrics measure compression and restored-cache fidelity, not closeness to published numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.

## Changed

- Recomputed slice-level `compression_ratio` from `original_bytes_16bit` and `compressed_bytes` instead of trusting the reported per-prompt ratio average.
- Added `compression_accounting_error` to penalize artifacts whose reported compression ratios disagree with byte-derived ratios.
- Added tail-risk metrics: `max_next_token_kl`, `min_top1_agreement_percent`, `max_key_relative_mse`, and `max_value_relative_mse`. These make it harder to optimize only mean fidelity while hiding a bad prompt.
- Added required `description` fields for all metrics in `scoring/reference.json`.

## Runtime Concerns For The Runner

- The current produced artifacts have only four `per_prompt` rows, so each slice scores two rows. The added worst-case metrics help, but the split remains statistically small; if runtime allows, the next runner should regenerate metrics with more evaluation prompts before relying on train/test gaps.
- `top1_agreement_percent` and `quality_retention_percent` saturated at 100% in the recorded reproduction. KL and reconstruction-error metrics are the main differentiators unless a future method changes the top token.
- The split is artifact-based and lightweight, but it can only score rows the method already wrote. Future methods must keep writing `per_prompt` rows with byte counts and fidelity metrics for both train and test scoring to work.
