"""Compare trained model on fixed held-out windows: PyTorch vs C++ vs ONNX Runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
import onnxruntime as ort
from data import load_split
from train import TwoExit

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--run", type=Path, required=True)
a = p.parse_args()
torch.set_num_threads(1)
x, y, subjects, hashes = load_split(a.data, "test")
report = json.loads((a.run / "report.json").read_text())
assert all(report["sha256"][k] == v for k, v in hashes.items())
assert set(report["subjects"]["train"]).isdisjoint(subjects)
assert set(report["subjects"]["validation"]).isdisjoint(subjects)
assert hashlib.sha256((a.run / "har.sf").read_bytes()).hexdigest() == report["graph_sha256"]
model = TwoExit(np.zeros(9, np.float32), np.ones(9, np.float32))
model.load_state_dict(torch.load(a.run / "model.pt", map_location="cpu", weights_only=True))
model.eval()
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession(str(a.run / "har.onnx"), sess_options=options,
                               providers=["CPUExecutionProvider"])
rng = np.random.default_rng(2026)
idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 16, replace=False) for c in range(6)])
with torch.no_grad():
    ref = [z.numpy() for z in model(torch.from_numpy(x[idx]))]
onnx = session.run(["shallow", "full"], {"window": x[idx]})
for actual, expected in zip(onnx, ref):
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
native = [[], []]
binary = Path(__file__).resolve().parents[1] / "build" / "siliconforge"
with tempfile.TemporaryDirectory() as d:
    window = Path(d) / "window.txt"
    for i in idx:
        np.savetxt(window, x[i], fmt="%.9g")
        for out, mode in zip(native, ("shallow", "full")):
            result = json.loads(subprocess.check_output(
                [binary, a.run / "har.sf", window, mode], text=True))
            assert result["route"] == mode
            out.append(result["logits"])
for actual, expected in zip(native, ref):
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
for output in (native, onnx):
    for actual, expected in zip(output, ref):
        np.testing.assert_array_equal(np.argmax(actual, axis=1), expected.argmax(1))
result = {"status": "passed", "test_windows": int(len(idx)), "sample_seed": 2026,
          "samples_per_activity": 16, "rtol": 3e-4, "atol": 3e-5,
          "native_max_abs_error": [float(np.max(np.abs(v-r))) for v,r in zip(native,ref)],
          "onnx_max_abs_error": [float(np.max(np.abs(v-r))) for v,r in zip(onnx,ref)],
          "native_and_onnx_class_agreement": True, "onnxruntime": ort.__version__,
          "sample_subjects": sorted(set(subjects[idx].tolist()))}
(a.run / "parity.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
