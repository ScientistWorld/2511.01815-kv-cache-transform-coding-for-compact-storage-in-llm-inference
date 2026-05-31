# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 07:35] - core_claim
- Ran the actual kvtc pipeline end to end on Qwen2.5-1.5B-Instruct: calibration, PCA projection, DP bit allocation, scalar quantization, DEFLATE storage, decompression, and restored-cache decoding.
- `kvtc16x` achieved 81.8x compressed-token storage reduction with 100% next-token top-1 agreement on the compact prompt suite.

### [2026-05-31 07:36] - core_claim_plus
- Extended the same implementation to `kvtc8x`, `kvtc16x`, and `kvtc32x` score entries.
- `python validate.py --compare` passes with artifact-based evaluation and method/eval import separation intact.

### [2026-05-31 08:00] - core_claim_plus
- Continuation audit confirmed the prior `core_claim_plus` claim: the method is not a surrogate, scores come from method artifacts, and evaluation remains separated from `method/`.
- Fixed `scripts/reproduce.sh` so the end-to-end reproduction reruns the scored three-target sweep instead of only the single 16x path.
