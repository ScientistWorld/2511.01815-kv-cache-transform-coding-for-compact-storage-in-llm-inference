# Design Notes (current design; iteration 11 hardening)

The earlier artifact-based design (method-written `metrics.json` with
`per_prompt` rows) was removed. `redteam/REPORT.md` showed that any score could
be fabricated under it. `HARDENING.md` gives the full rationale, numbers and
remaining risks.

- **Interface.**
  - A codec entry is `checkpoints/<name>/codec.json` naming a module with
    `load`, `encode` and `decode`.
  - `eval/train` and `eval/test` are independent copies. They share no code
    and never import `method/`.
  - Each runs the codec in a sandboxed CPU child process:
    `eval/*/codec_worker.py`, which uses audit hooks plus Landlock.
- **Who controls what.** The evaluator fixes:
  - the model, contexts, queries and seeds;
  - the sink and window (4 / 128);
  - the operating points (16x, 32x) and the byte accounting;
  - the failure values and the test size (96 hidden and 48 visible contexts).

  The method only provides the codec and its state (256 MiB cap).
- **Scoring.**
  - The primary metric is KL, with coefficients KL −0.4, retrieval 0.3,
    top-1 0.2 and perplexity −0.1.
  - Spreads are the reference's seed std (5 seeds), stored in
    `scoring/reference.json`.
  - The paper's numbers are kept under `_paper_*` keys.
- **Self-checks.**
  - The RoPE parameters handed to codecs are verified against the model's
    layer-0 `k_proj` output at evaluator start-up.
  - The sandbox status per entry is recorded in `_diagnostics`.
