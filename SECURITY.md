# Security and distribution boundary

The static Inference Studio contains a hash-verified model, local JavaScript
inference and frozen aggregate evidence. It does not ship the PyTorch, ONNX,
ONNX Runtime, NumPy, native executable or research data pipelines, and has no
backend, API keys, or sensor upload endpoint. Inputs remain local to the browser.

The research requirements and CI pins preserve the original reproducible
experiment. They are not a recommended production environment. The v0.8 scan
recorded eight Torch 2.8.0 and twelve ONNX 1.18.0 advisory entries; at least one
Torch record had no listed fix at that scan. The independent upgrade workflow
checks newest stable CPU candidates, exact frozen graph export, held-out
interop, and an advisory scan. No stable training release is authorized if the
scanner is unavailable, skips a component, finds vulnerabilities, or parity
fails. Never process untrusted checkpoints with the research environment;
the qualification fetches one known checkpoint and verifies its SHA-256 before
loading it in weights-only mode. An audit is point-in-time evidence, not a
security certification.

Use the public studio with generated inputs for demonstrations. Native binaries
remain development candidates; their host system dependencies are outside the
browser release scope. Report a reproducible issue privately to the repository
maintainer; do not attach credentials or private sensor data.
