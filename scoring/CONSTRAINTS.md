# Constraints

Future methods must use the same model, prompts, token limits, sink-token policy, recent-window policy, and evaluation artifact schema unless they add a clearly named new experiment.

Do not change `eval/` to call a specific method implementation. Evaluation must remain artifact-based and method-agnostic.

Compression ratios are measured against 16-bit KV tensors for the compressed token region. Methods must report both compression and fidelity; quality without compression, or compression without restored-cache fidelity, does not satisfy the target.
