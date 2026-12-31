# SiliconForge — native conditional execution and benchmark qualification

Portfolio project 03/10: hardware-aware conditional neural execution. CPU-only, no purchased hardware, no paid services.

## Build and verify

Python 3.12, NumPy, Make, C++17 compiler, and OpenSSL development headers (libssl-dev on Ubuntu). From the repository root:

```sh
python -m pip install -r requirements-test.txt
make test
python python/demo.py
```

The synthetic demo uses **untrained** weights and illustrative latency estimates, not real accuracy or hardware performance evidence. It exercises forced full, confident early exit, full fallback and abstention.

## Architecture

Raw [9 channels × 128 time steps] → per-channel train-only standardization → Conv1d/ReLU (16 channels, kernel 3, same padding) → global average + shallow linear head; optionally → Conv1d/ReLU (32 channels) → global average + deep linear head. Outputs are six logits (classes 0–5). The native executable is independent of PyTorch and NumPy.

SFGRAPH1 is a strict fixed-architecture FP32 text format: magic token followed by mean[9], scale[9], conv1 weights[16,9,3], bias[16], shallow weights[6,16], bias[6], conv2 weights[32,16,3], bias[32], deep weights[6,32], bias[6]. Tensors are C-order flattened, whitespace separated. Raw windows likewise contain 1152 channel-major values. A different graph version, missing/trailing/nonfinite values, nonpositive scale and activation overflow fail closed.

```sh
build/siliconforge model.sf window.txt full
build/siliconforge model.sf window.txt shallow
build/siliconforge model.sf window.txt auto 0.85 2.0 0.5 1.5
```

Auto parameters are threshold, budget_ms, shallow estimate_ms, and **total conditional full path** estimate_ms. They must be measured for a specific host and workload before any performance claim. If the shallow stage exceeds the estimated budget, or confidence is insufficient and the full path cannot fit, the system abstains rather than returning an unqualified label. This is estimate-based admission, not a hard real-time guarantee or a calibrated probability.

## Real-data milestone

Obtain the official UCI HAR dataset from https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones and extract the directory containing train/ and test/. Do not use feature tables in place of raw inertial windows. On a free CPU environment with PyTorch installed:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt
python python/train.py --data "/path/to/UCI HAR Dataset" --output runs/har --seed 2026
build/siliconforge runs/har/har.sf runs/har/sample.txt full
python python/qualify.py --data "/path/to/UCI HAR Dataset" --run runs/har
```

Training uses dual supervised losses; internal validation holds out whole training subjects. The official test subjects are kept separate, and normalization is fit on training subjects alone. Threshold selection targets a validation macro-F1 loss no worse than 1 percentage point; test quality is reported separately, not guaranteed. The report records source-file hashes, group IDs, seeds, model digest and test metrics. The real-data GitHub Actions workflow verifies the official archive against a SHA-256 previously recorded in the AERION project, trains on CPU and compares both exits with PyTorch and ONNX Runtime across 96 fixed held-out windows. The real-data workflow passed ([run 52681407268](https://github.com/bnssaanirudh/SiliconForge/actions/runs/52681407268)). The shallow and full macro-F1 are 87.43% and 87.98% on 2,947 test windows; the validation-selected threshold accepted shallow on 100% of held-out windows. This does not demonstrate useful adaptive scheduling. Native latency and optimization claims require separate evidence.

## Qualification and next milestones

- v0.1 (complete locally): versioned graph, deterministic C++ native execution, early/full/abstain paths, independent NumPy parity, malformed input rejection, grouped split/loader tests, CI workflow configuration.
- v0.2: real UCI HAR training on CPU, pinned raw-source manifest and independent PyTorch/native/ONNX Runtime parity on held-out data.
- v0.3: in-process benchmarking with warmup, repeated measurements, p50/p95, peak memory, host and thread metadata; calibrate total conditional path cost and plot measured quality/latency frontier.
- v0.4: calibrated confidence, host-bound measured budgets, frozen policy sweep, held-out quality/cost qualification and reproducible native replay. See [v0.4 policy protocol](docs/v0.4-policy.md).
- v0.5: reusable arena, scalar/time-major/SIMD variants, bounded batches, and matched reference performance qualification. See [optimization protocol](docs/v0.5-optimization.md).
- v0.6 onward: backend comparators and external-device datasets.


No semiconductor, embedded-device, clinical, or production-readiness claims. Native GCC/Clang CI, real HAR qualification and desktop/mobile UI qualification passed at the audited v0.2 baseline. The v0.3 reference benchmark and same-runner repeat passed, alongside native, training and UI regression checks.

## Interactive inference studio

Serve the static browser frontend on localhost (no API key or server-side inference):

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory web
```

Open http://127.0.0.1:8765/. The interface uses the real qualified SFGRAPH1 weights from [CI run 52681407268](https://github.com/bnssaanirudh/SiliconForge/actions/runs/52681407268), with a pinned SHA-256, local synthetic demonstration stimuli and optional local-only raw input. Model-quality and numerical parity figures come from the archived qualification artifact (22 source files hashed; 96 held-out windows in parity). Browser timings are not native timings; budget estimates are illustrative. The visualization illustrates the computation, not a physical chip. 
Run `make && node --test web/tests/engine.test.mjs` to compare browser FP32 outputs with C++.

## v0.3 native benchmark

See [benchmark protocol](docs/v0.3-benchmark-methodology.md) and [verified baseline manifest](docs/v0.3-baseline-manifest.json). The reusable native executor preserves SFGRAPH1/CLI semantics. Run a three-trial in-process benchmark with the pinned trained model; raw timings, diagnostics, host and workload manifests are exported. This is a reference measurement, not a claimed optimization speedup.

**v0.3 qualified:** [first 100 task ledger and measured benchmark](docs/v0.3-first-100-qualification.md) — 16,416 timed calls and 2,052 separate diagnostic traces; 48 real held-out windows + 9 synthetic. Forced shallow p50 31.14 µs, forced full p50 129.47 µs for the held-out subgroup on the single CI host. This measures different paths; it is not an optimization speedup or physical device result. Next: [measured adaptive policy](https://github.com/bnssaanirudh/SiliconForge/issues/1).


## v0.4 calibrated policy — qualified with fixed-path outcome

[Protocol and results](docs/v0.4-policy.md) · [Qualification manifest](docs/v0.4-qualification.json) · [CI run 52687628930](https://github.com/bnssaanirudh/SiliconForge/actions/runs/52687628930).

The frozen policy passed its quality and coverage targets on all 2,947 held-out windows (87.43% macro-F1, 100% coverage, zero observed deadline misses), but every prediction took the shallow exit. Fixed full achieved 87.98%. The measured nontrivial route-mix gate failed, so no adaptive benefit is claimed and a fixed-path baseline remains recommended. Native profile identity is Linux-host/session-specific; no hard deadline or physical hardware guarantee.


## v0.5 native optimization — qualified

[Protocol and results](docs/v0.5-optimization.md) · [Qualification manifest](docs/v0.5-qualification.json) · [CI run 52689111083](https://github.com/bnssaanirudh/SiliconForge/actions/runs/52689111083).

On the matched x86-64 CI host, AVX2 reduced median held-out forced-full computation from 119.203 µs to 15.733 µs (**7.58× speedup**; limited three-trial bootstrap interval 7.43–7.68×). All 2,947 official test windows matched both exits across reference and optimized variants; full macro-F1 remained 87.98%. Warm optimized execution performs zero core heap allocations using a 24,704-byte aligned arena. No physical-device performance or adaptive-routing gain is implied. Use the explicit optimized API or opt-run command; legacy and measured-profile policy paths remain unchanged until recalibrated.

## v0.6 interoperability — qualified

[Graph format, comparator protocol and quantization research](docs/v0.6-interoperability.md). SFBIN1 is a strict binary representation of the same fixed graph; SFGRAPH1 stays supported. CPU-only matched PyTorch and ONNX Runtime evaluation uses the original hash-pinned checkpoint. INT8 and FP16-storage prototypes are experimental, not selected production kernels.


[Verified CI evidence](https://github.com/bnssaanirudh/SiliconForge/actions/runs/52713435335) · [Frozen qualification manifest](docs/v0.6-qualification.json). The original checkpoint re-export matches the pinned graph; binary serialization reduces bytes from 29,531 to 9,832. All 2,947 official windows preserve class predictions across tested FP32 runtimes. On the matched CPU host, AVX2 leads single-window shallow inference (7.15 µs vs ONNX 16.96 µs), while ONNX leads full and batch-16 inference. Experimental INT8 preserves comparable F1 but is substantially slower in NumPy; FP32 remains the default.

## v0.7 model research / v0.8 hardening

[Research protocol and data provenance](docs/v0.7-model-research.md) · [Native input hardening and security gate](docs/v0.8-hardening.md). Preregistered CPU-only model studies, experimental HHAR preprocessing (real cross-device transfer blocked pending verified sensor mapping), strict native decimal parsing, seeded malformed-input testing, sanitizers and dependency-audit evidence. Existing qualified FP32 runtime remains the reference.


[Verified research evidence](docs/v0.7-qualification.json): eleven candidates, three matched baseline seeds, 2,947 official test windows, thirteen synthetic perturbations. Original qualified model retained; HHAR real transfer blocked. [Verified hardening evidence](docs/v0.8-qualification.json): 158 native and 158 ASan/UBSan malformed-input cases passed; Python dependency audit has open advisories against the pinned training/comparator versions, so security release gate remains blocked. No claim of production readiness.

## v0.9 development candidate — Studio, SDK, research audit

See [studio and SDK guide](docs/v0.9-studio-sdk.md), [research audit](docs/v0.9-research-audit.md), [audit output](docs/v0.9-audit.json), [task ledger](docs/v0.9-task-ledger.md), and [placement walkthrough](docs/v0.9-demo.md).

    make test
    build/siliconforge --help
    build/siliconforge inspect web/assets/har.sf
    python3 -m http.server 8765 --bind 127.0.0.1 --directory web

The studio runs in a secure local context and verifies frozen graph and evidence digests. This is a development candidate, not a stable release. Python security findings, external device transfer and public deployment qualification remain open. No paid services, no physical hardware required.

## Final roadmap extensions (experimental)
See [tasks 901–1000 extension protocol, maintenance and scope](docs/v1.0-extensions.md). Optional graph/scheduler, learned selector, policy-only studio sessions, offline SDK wheel, WASM and additional runner/dataset qualification do not replace the pinned v0.9 graph or change release status.
The [final extension qualification](docs/v1.0-extensions.md#verified-outcomes--31-december-2026) and [machine-readable manifest](docs/v1.0-extension-qualification.json) record matched checksums, ARM64, WASM, alternative dataset, wheel and container results. The stable release remains blocked by the training dependency audit.
