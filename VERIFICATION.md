# Verification Report

## Iteration 11 (hardening): supersedes the sections below

The sections below describe the earlier artifact-based gym, which iteration 11
replaced. The current state:
- `python validate.py --post-design` passes.
- `scoring/scores_{train,test}.json` come from reference runs only (job
  `5576ff99-781`).
- Every red-team shortcut scores the worst value.
- The paper's direction is reproduced under seed noise.

See `HARDENING.md`.

---


## Initial Assessment

The workspace entered this final check with a previously claimed `core_claim_plus`, but the active repository state had been downgraded to `method_runs` after a method-fidelity audit. The implementation now includes RoPE-aware key handling and artifact-only scoring.

After fixes, job `67727c44-d6f` regenerated the method artifacts and scores with the corrected RoPE-aware implementation. Static checks are healthy: validation passes, `eval/` remains independent from `method/`, the download target for the public model resolves successfully, and no committed script or method code depends on `/home/user/shared`.

## Issues Found

- Critical, fixed: the corrected RoPE-aware implementation initially lacked a successful compute run. Job `67727c44-d6f` completed the rerun and regenerated `scores.json`, `scores_train.json`, and `scores_test.json`.
- Critical, fixed: job `847dc900-819` reached the corrected method's evaluation loop but failed while serializing summary metrics because raw logit vectors were included in a scalar averaging helper.
- Minor: method-agnostic evaluation documentation referenced the original paper benchmark context more directly than necessary for from-scratch agents.
- No scoring fabrication, wall-clock metric, author-deviation metric, `shared/` portability dependency, or `eval/` to `method/` import was found.

## Fixes Applied

- Tightened `briefing/evaluation.md` so it describes the task and artifact interface without naming the paper's method or full benchmark suite.
- Tightened `scoring/EXPERIMENTS.md` to keep the experiment description method-agnostic.
- Fixed `method/run_kvtc_experiment.py` so method-side summary metrics average only scalar numeric fields; raw logits and reconstruction artifacts remain in `per_prompt` rows for evaluation.
- Reran the corrected RoPE-aware sweep in job `67727c44-d6f`; `python validate.py --compare` and `python validate.py --post-design` passed.

## Final Judgment

The workspace is ready for gym use. Improve-mode agents can build on the implemented method, and from-scratch agents can use the method-agnostic problem, data, and evaluation surfaces without being handed the paper's algorithm.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: compact fidelity-proxy benchmark rather than the paper's full downstream long-context suite.
