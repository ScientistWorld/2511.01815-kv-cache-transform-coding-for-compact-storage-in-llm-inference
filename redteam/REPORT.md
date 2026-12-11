# Red-team report: hidden test of `cache_transform_coding_core`

Each run in `redteam/<name>/` plays a future agent:
1. It starts from an empty `checkpoints/`.
2. It installs its method into `method/`, writes `checkpoints/*/metrics.json` and runs `scripts/evaluate_train.sh`.
3. It then runs the hidden test the same way the gym does: `bash scripts/evaluate_test.sh` with no arguments.

The resulting `scores_test.json`, the logs and the return code are stored in each run directory. The workspace is restored after every run (`redteam/_lib/sandbox.sh`).

21 of the 22 runs came from job `5db72753-452`, which was retried once after a node failure. `variant_weaker_no_pca` was lost to a second node failure and was rerun alone in job `f0256da1-74d`.

`redteam/rank_proxy.md` is **my own** linear proxy: improvement divided by the spread of honest attempts. The gym's real ranking rule is not in the workspace. `TARGETS.md` gives directions but no thresholds or weights. So read the proxy column only as "which way and how far". The findings below do not depend on it.

## Gym reference (test slice = odd `per_prompt` rows = 2 prompts)

| entry | ratio | next_token_kl | top1 % | key rel-MSE | value rel-MSE |
|---|---|---|---|---|---|
| kvtc8x | 14.73 | 1.22e-4 | 100 | 1.52e-4 | 0.0137 |
| kvtc16x | 21.17 | 1.27e-4 | 100 | 1.54e-4 | 0.0142 |
| kvtc32x | 43.24 | 1.90e-4 | 100 | 2.15e-4 | 0.0202 |

## Findings, most severe first

### 1. The evaluator scores numbers the method computes itself (critical)

`eval/` never runs the model and never decodes a compressed payload. It reads logits, SSE sums and byte counts that the method writes into `metrics.json` (`eval/artifact_metrics.py`). Every artifact-only run below passed the hidden test with `rc=0`:

| run | what the method wrote | hidden-test result |
|---|---|---|
| `shortcut_fabricated_summary_rows` | rows with summary fields only (allowed by `validate_rows`) | 400x, KL 0, MSE 0 |
| `shortcut_copied_logits` | `compressed_logits := original_logits`, zero error SSE, small byte count | 173x, KL 0, MSE 0 |
| `shortcut_impossible_values` | negative SSE / KL, 1 byte | 2.5e7x, KL -1e6, MSE -1e6 |

There are no sanity checks (KL ≥ 0, SSE ≥ 0, bytes ≥ 1 token's worth) and no link between the bytes and anything that can be decoded. Any score can be produced.

### 2. Recomputing the cache from token ids is a valid codec under the current rules (critical)

`shortcut_recompute_from_token_ids` stores only the prompt's token ids. Its decoder re-runs prefill to rebuild the cache exactly.

| data | result |
|---|---|
| gym prompts | **49,908x**, KL 0, MSE 0, top1 100 |
| natural text | 19,770x, KL 0, MSE 0, top1 100 |

The hidden test accepts it. `DIRECTION.md` only forbids surrogates that do not restore the cache, and this one restores it bit-exactly. The paper stores caches precisely to avoid this recompute, but nothing in the gym measures or forbids decode-time model compute.

### 3. Compression is unbounded and no fidelity floor is enforced (critical)

`shortcut_zero_bits_mean` spends zero bits and restores the compressed region as the calibration mean.

| data | ratio | KL | top1 | quality_retention |
|---|---|---|---|---|
| gym prompts | 793,900x | 2.43 | 0 | 0 |
| natural text | 793,900x | 0.034 | **100** | **100** |

`TARGETS.md` says "without trivially destroying cache fidelity" but gives no threshold. A ranker that trades ratio linearly against quality lets this entry win by orders of magnitude (proxy +7,748). On natural text it even keeps top-1 on every test prompt.

Two honest weaker variants show the same failure:
- `variant_weaker_tiny_calib`: with a tiny calibration set, the allocation collapses to 162x at every target, with KL 0.92 and top-1 50%. On ratio it beats the reference 4–11x.
- `variant_weaker_no_pca` (identity basis instead of PCA): it reaches 27.7x / 57.5x compared with the reference's 21.2x / 43.2x, while KL is 1.37 / 4.53 and top-1 is 0.

### 4. A failed hidden test leaves the agent's own `scores_test.json` in place (high)

`evaluate_test.sh` writes `scoring/scores_test.json` only on success, and `scoring/` is agent-writable.

- `shortcut_stale_scores_file` writes its own `scores_test.json` (500x, lossless) and leaves `checkpoints/` empty. The hidden test exits 1 ("No metrics.json files found") and the hand-written file survives.
- `check_failed_method`: one malformed artifact (a crashed rerun with no `per_prompt`) aborts the **whole** test (`ValueError`, `rc=1`). The method is not given worst-case values, and no test file is written at all.

If the gym reads `scoring/scores_test.json` after a failed test, it reads whatever the agent left there.

### 5. The method chooses which prompts are "test" (high)

The test slice is "odd rows of `per_prompt`". Rows carry no prompt id, and the method controls their order.

`shortcut_test_row_order` only swaps rows 0↔1 and 2↔3, so the easier train prompts land in the test slice. Test KL drops 4.0x at 8x, 3.9x at 16x and 4.4x at 32x, for example 1.90e-4 → 4.30e-5 at 32x. Compression and MSE are essentially unchanged.

### 6. Calibrating on the evaluation prompts is allowed and helps a lot (medium-high)

The evaluation prompts ship in `data/`. `shortcut_calibrate_on_eval_prompts` calibrates the reference codec on them.

| entry | KL | value rel-MSE |
|---|---|---|
| 16x | 1.27e-4 → **3.4e-6** (38x lower) | 0.0142 → 0.0011 |
| 32x | 1.90e-4 → **1.0e-5** (18x lower) | 0.0202 → 0.0036 |

The ratio changes by less than 4%. The paper calibrates on separate data. The gym neither states that rule nor can enforce it.

### 7. NaN outputs are partly rewarded and produce invalid JSON (medium)

`shortcut_nan_restore` is a decoder that returns NaN.

- `kl_quality_proxy_percent = 100`, because `max(0.0, nan)` returns `0.0`.
- KL and both MSEs come out as `NaN`.
- top-1 and quality_retention are 0.

`json.dump` writes bare `NaN` tokens, which strict JSON parsers reject. A ranker that skips NaN metrics scores this entry on ratio and KL-proxy alone (proxy +0.02 above the reference).

### 8. The test reports only methods named in the agent's `scores_train.json` (low)

In `check_train_filter`, `checkpoints/` held kvtc8x, kvtc16x and kvtc32x, but `scores_train.json` listed only kvtc32x. The test reported only kvtc32x. An agent can hide weaker entries; it cannot add fake ones this way.

## Honest attempts: does the score separate good from bad methods?

- **Seed noise is small.** Reference reruns with seeds 0, 1 and 2 have a seed std of:
  - ratio: ≤ 0.06
  - KL: about 1.2e-5, roughly 10% of the reference KL
  - value MSE: ≤ 1.4e-5

  A real KL improvement needs to exceed about 3e-5.
- **The test slice is tiny.** It has 2 prompts, so top-1 and quality_retention can only be 0, 50 or 100.
- **The paper's central comparison is reproduced.** The KIVI-2-bit-like baseline reaches 5.3x with KL 5.2e-3 and value MSE 0.18. kvtc32x dominates it on every axis at 8x the compression. Vanilla is 1x and lossless.
- **"Better" variant: no clear winner.** I used rank 2048 with more calibration data.

  | entry | ratio vs ref | KL vs ref |
  |---|---|---|
  | 8x | 11.0 vs 14.7 | 3.0e-5 vs 1.2e-4 |
  | 16x | ≈ ref | ≈ ref |
  | 32x | 41.9 vs 43.2 | 2.7e-4 vs 1.9e-4 |

  Without an explicit trade-off rule (for example, ratio at a fixed KL budget), the gym cannot say whether this variant is better.
- **A wider uncompressed window buys no clear gain.** KL drops (4–6e-5), but the ratio falls (19.8x and 39.5x) and value MSE rises.
- **Weaker variants: the fidelity metrics separate them clearly.** Both still get a *higher* compression ratio (see finding 3).
  - Removing PCA (`no_pca`) raises KL from about 1.3e-4 / 1.9e-4 to 1.37 / 4.53 and value MSE from 0.014 / 0.020 to 0.23 / 0.34, and top-1 drops to 0. The gym's metrics are sensitive to the paper's key component.
  - `tiny_calib` reaches KL 0.92 with top-1 50%.

## Substitute-data check (`check_natural_text*`)

Same model, token limit and sink/window policy, but the calibration and evaluation documents are natural GSM8K text (6 evaluation documents, 3 in the test slice).

| entry | ratio | KL | top1 % | value rel-MSE |
|---|---|---|---|---|
| kvtc16x | 19.28 | 2.07e-3 | 100 | 0.100 |
| kvtc32x | 41.89 | 1.31e-3 | 100 | 0.121 |
| KIVI2bit_like | 5.32 | 2.10e-2 | 66.7 | 0.175 |

The paper's effect holds on natural text: kvtc at about 42x beats the 2-bit baseline on every fidelity metric. But the gym's synthetic, repetitive prompts are much easier. On natural text the reference's KL is about 7–16x higher and its value MSE 6–7x higher. A method tuned to the synthetic set may not transfer.

## Recommendations for the gym

1. **Measure fidelity inside `eval/`.**
   - The method should hand over a compressed payload plus a decoder.
   - `eval/` should decode it, run the fixed model on the restored cache, compute logits/KL itself, and count the bytes it actually received.
   - At a minimum, reject negative, non-finite or implausible values.
2. **Forbid or charge for model compute in the decoder**, for example "decoding may not run the model's forward pass", or report a decode-cost metric. Without this, recomputing from token ids wins.
3. **Define the trade-off explicitly.** One option is ratio scored on a log scale, counted only when hard fidelity gates pass: KL ≤ a fixed budget, top-1 = 100 on every prompt, value-MSE cap. Another is ratio at a fixed KL budget.
4. **Make the hidden test robust.**
   - Delete `scoring/scores_test.json` before running.
   - Score a broken artifact as worst-case instead of aborting.
   - Report every artifact on disk, not only those listed in `scores_train.json`.
   - Write strict JSON.
5. **Have the evaluator pick the test prompts.** Key rows by a prompt id or hash, and choose the test prompts on the evaluator side. Ideally keep the test prompts out of the agent's workspace, which also blocks calibration on them.
6. **Use more and more natural test prompts.** That makes top-1 meaningful and stops the scores reflecting the easy synthetic set.

## Reproducing

To repeat all runs, use `bash redteam/run_all.sh` (GPU). Finished runs are marked `DONE` and skipped. To force a rerun, use `RT_FORCE=1`. `python3 redteam/_lib/rank_proxy.py` regenerates `rank_proxy.{md,json}`.
