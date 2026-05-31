# Method

The paper proposes kvtc, a transform coder for LLM KV caches. It calibrates once per model, separately for keys and values:

1. Run calibration prompts through the model and collect KV tensors.
2. Exclude attention sink tokens and the most recent sliding-window tokens from compression.
3. Concatenate selected layer/head features for each token position into one row.
4. Compute a PCA basis from centered calibration rows.
5. Project cache rows into PCA coordinates.
6. Use dynamic programming to choose contiguous PCA-coordinate groups and bit widths, including zero-bit removal of trailing components.
7. Quantize grouped PCA coefficients with shared scale/shift metadata.
8. Pack quantized symbols and apply DEFLATE.
9. For decoding, decompress, invert the PCA projection, restore the uncompressed sink/window tokens, and pass the restored KV cache to the model.

The paper's default large-scale setting keeps `s = 4` oldest sink tokens and `w = 128` most recent tokens uncompressed, uses a 50/50 FineWeb and OpenR1Math calibration mix, removes rotary position effects for keys, and evaluates downstream tasks such as GSM8K, MMLU, Qasper, Lost-in-the-Middle, RULER, AIME, LiveCodeBench, and MATH-500.

This reproduction implements the same core computational pipeline at smaller scale, using real transformer KV caches and a target 16x pre-DEFLATE compression budget. The current Qwen2.5 smoke test compresses the stored cache tensors emitted by Hugging Face; full RoPE-neutral pre-rotation hooks are documented as a remaining scale/detail extension.
