# Method (the paper's kvtc and this implementation)

kvtc (KV Cache Transform Coding; Staniszewski & Łańcucki, 2025) is a
transform coder. It calibrates once per model, separately for keys and values,
and is then applied to any cache.

1. **Features.** For every token position, the keys (or values) of all layers
   and KV heads are concatenated into one row of p = 28·2·128 = 7168 features.
   RoPE is removed from keys first and re-applied after decoding.
2. **PCA.** n positions are sampled from the caches of a calibration corpus
   (attention sinks excluded). The basis is the eigenvectors of the feature
   covariance. With p = 7168 below the paper's 8K cutoff, the basis is exact and
   full-rank.
3. **Bit allocation by dynamic programming** (paper Sec. 3.2, App. B.17).
   Leading PCA coordinates are split into contiguous groups of size
   {1, 16, 64, 256, 1024}. Each group gets a type: None (dropped), int2, int4 or
   fp8 (E4M3). Each row of each group stores a 16-bit shift and a 16-bit scale.
   The DP minimises the squared reconstruction error on calibration rows under
   a budget of 16·p/CR bits per row. kvtcCRx therefore means a compression ratio
   of CR before entropy coding.
4. **Quantize and pack** the coordinates, then **DEFLATE** the byte stream
   (zlib).
5. **Decode** inverts each step: inflate, dequantize, project back, add the
   mean, re-apply RoPE.

The paper keeps s = 4 sink tokens and the w = 128 most recent tokens
uncompressed and calibrates on a 50/50 mixture of FineWeb and OpenR1-Math. It
reports 16x-32x (and up to 64x) with downstream accuracy (GSM8K, MMLU, QASPER,
Lost-in-the-Middle, RULER) close to the uncompressed cache. It clearly beats
2-bit quantization (KIVI, GEAR, about 5x) and token eviction (H2O, TOVA).

## This implementation

| file | role |
|---|---|
| `method/kvtc.py` | core library: RoPE removal, PCA, block error tables, DP, quantizers, packing, payload format |
| `method/calibrate.py` | GPU calibration; writes `checkpoints/<name>/` |
| `method/codec_kvtc.py` | the codec module loaded by the evaluator |
| `method/specs/reference.json` | reference entries `kvtc`, `pca_truncate` and `zero_info` |
| `method/specs/variants.json` | seeds, rate control, keep-RoPE, tiny calibration and no-PCA variants |

**Paper settings kept:**
- 50/50 FineWeb / OpenR1-Math calibration documents of 1K–4K tokens, giving a
  320K-position pool;
- n = 200K sampled positions (the paper's ablation goes up to 160K);
- DP on the first 32K sampled rows;
- full-rank exact PCA;
- the paper's group sizes and types and 16-bit per-group shift/scale;
- DEFLATE;
- s = 4 and w = 128, fixed by the evaluator.

The allocation used for a target ratio is the DP allocation for that ratio, as
in the paper. The DP alone guarantees the ratio before DEFLATE, and DEFLATE
adds about 15%.

**Scaled down:**
- the model (1.5B instead of 8–12B);
- the context length (about 1.4–1.7K tokens);
- the benchmarks, which become teacher-forced fidelity probes of the same kinds
  (key-value retrieval, GSM8K 8-shot, held-out perplexity).

Reproduce with `bash scripts/method.sh` (calibration, about 15 min on one A100)
followed by `bash scripts/evaluate_train.sh`.

**Baselines in the score files:**
- `pca_truncate`: the paper's -DPQ ablation (App. B.9), which keeps the top p/CR
  PCA coordinates in fp16 and drops the rest;
- `zero_info`: stores nothing and restores the calibration mean;
- `kivi2bit`: KIVI-style 2-bit quantization, about 5.2x, so it fails both
  operating points, as in the paper where it only reaches 5x.
