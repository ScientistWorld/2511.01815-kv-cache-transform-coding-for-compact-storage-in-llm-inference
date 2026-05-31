# Paper's Method

## Key Contribution

The paper introduces kvtc, a KV cache transform coder for storage and transfer between inference phases. It keeps the base model unchanged and restores a standard KV cache before generation, but stores stale cache blocks in a much smaller encoded form.

## Approach

kvtc has three phases:

- **Calibration:** For each model and target compression setting, collect representative KV caches, exclude especially sensitive positions, undo rotary positional effects for keys, center the collected features, and compute PCA-style orthonormal projection bases for keys and values. A dynamic program then assigns bit widths to transformed components under the compression budget.
- **Compression:** For a cache to be stored, project keys and values into the calibrated basis, retain the selected components, quantize them with the assigned bit widths and scaling factors, pack the symbols, and apply lossless entropy coding.
- **Decompression:** Decode the packed stream, dequantize the transformed coefficients, apply the inverse projection, restore positional treatment where needed, and pass the reconstructed KV cache back to the model for ordinary attention and decoding.

The design is motivated by observed redundancy across KV heads and layers, including the fact that aligned heads share substantial low-rank structure. The paper also keeps the oldest attention-sink tokens and most recent sliding-window tokens uncompressed because those positions are disproportionately important for downstream attention behavior.

## Main Claims

- **Primary claim:** KV caches can be compressed to about 20x their original 16-bit storage size with negligible degradation on a broad set of downstream tasks.
- **Compression-quality trade-off claim:** Higher ratios, around 40x or more, are possible for some models and tasks with modest additional quality loss.
- **Serving claim:** Restoring a compressed cache can reduce time-to-first-token substantially compared with recomputing a long prompt cache from scratch.
- **Generality claim:** A brief model-level calibration is sufficient across several model families and task domains, including base, instruct, and reasoning models.
