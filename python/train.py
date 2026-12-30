"""Train a small two-exit HAR classifier; choose routing on validation subjects only."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from data import load_split, group_validation, macro_f1
from graph import export, oracle


class TwoExit(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 9, 1))
        self.register_buffer("scale", torch.tensor(scale).view(1, 9, 1))
        self.conv1 = nn.Conv1d(9, 16, 3, padding=1)
        self.shallow = nn.Linear(16, 6)
        self.conv2 = nn.Conv1d(16, 32, 3, padding=1)
        self.deep = nn.Linear(32, 6)

    def forward(self, x):
        a = torch.relu(self.conv1((x-self.mean)/self.scale))
        d = torch.relu(self.conv2(a))
        return self.shallow(a.mean(2)), self.deep(d.mean(2))

    def arrays(self):
        arrays = [self.mean.flatten(), self.scale.flatten(),
                  self.conv1.weight, self.conv1.bias,
                  self.shallow.weight, self.shallow.bias,
                  self.conv2.weight, self.conv2.bias,
                  self.deep.weight, self.deep.bias]
        return [a.detach().cpu().numpy() for a in arrays]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    if args.epochs <= 0:
        p.error("epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, subjects, manifest = load_split(args.data, "train")
    xt, yt, st, manifest_test = load_split(args.data, "test")
    if np.intersect1d(subjects, st).size:
        raise ValueError("official train/test subjects overlap")
    tr, va = group_validation(subjects, args.seed)
    if any(set(labels) != set(range(6)) for labels in (y[tr], y[va], yt)):
        raise ValueError("activity class missing in one split")
    mean = x[tr].mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    scale = np.maximum(x[tr].std(axis=(0, 2), dtype=np.float64), 1e-6).astype(np.float32)
    model = TwoExit(mean, scale)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(args.seed)
    criterion = nn.CrossEntropyLoss()
    training = np.flatnonzero(tr)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(training)
        for i in range(0, len(order), 64):
            idx = order[i:i+64]
            a, d = model(torch.from_numpy(x[idx]))
            labels = torch.from_numpy(y[idx])
            loss = criterion(a, labels) + criterion(d, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch+1}/{args.epochs}", flush=True)
    model.eval()

    @torch.no_grad()
    def outputs(values):
        a, d = model(torch.from_numpy(values))
        return a.argmax(1).numpy(), d.argmax(1).numpy(), a.softmax(1).amax(1).numpy()

    sv, dv, cv = outputs(x[va])
    full_f1 = macro_f1(y[va], dv)
    # Disable early exit if no validated threshold with a <=1 pp macro-F1 drop exists.
    candidates = sorted({float(v) for v in cv} | {0.0, 1.0})
    viable = [(float(np.mean(cv >= t)), t) for t in candidates
              if macro_f1(y[va], np.where(cv >= t, sv, dv)) >= full_f1 - .01]
    threshold = max(viable, key=lambda item: (item[0], item[1]))[1] if viable else None
    ss, ds, cs = outputs(xt)
    use_early = cs >= threshold if threshold is not None else np.zeros(len(yt), dtype=bool)
    arrays = model.arrays()
    # Verify the exact serialized architecture independently before writing a model.
    with torch.no_grad():
        a, d = model(torch.from_numpy(xt[:8]))
    for i in range(min(8, len(xt))):
        for actual, expected in zip(oracle(xt[i], arrays), (a[i].numpy(), d[i].numpy())):
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
    graph = args.output / "har.sf"
    export(graph, arrays)
    torch.save(model.state_dict(), args.output / "model.pt")
    torch.onnx.export(model, torch.from_numpy(xt[:1]), args.output / "har.onnx",
                      input_names=["window"], output_names=["shallow", "full"],
                      dynamic_axes={"window": {0: "batch"}, "shallow": {0: "batch"},
                                    "full": {0: "batch"}}, opset_version=17, dynamo=False)
    np.savetxt(args.output / "sample.txt", xt[0], fmt="%.9g")
    report = {
        "dataset": "UCI HAR, official inertial signals",
        "dataset_doi": "10.24432/C54S4K",
        "seed": args.seed, "epochs": args.epochs, "torch": torch.__version__,
        "subjects": {"train": np.unique(subjects[tr]).tolist(),
                     "validation": np.unique(subjects[va]).tolist(),
                     "test": np.unique(st).tolist()},
        "counts": {"train": int(tr.sum()), "validation": int(va.sum()), "test": len(yt)},
        "sha256": {**manifest, **manifest_test},
        "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "validation": {"full_macro_f1": full_f1, "threshold": threshold,
                       "early_fraction": float(np.mean(cv >= threshold)) if threshold is not None else 0.,
                       "routed_macro_f1": macro_f1(y[va], np.where(cv >= threshold, sv, dv)) if threshold is not None else full_f1},
        "test": {"shallow_macro_f1": macro_f1(yt, ss), "full_macro_f1": macro_f1(yt, ds),
                 "routed_macro_f1": macro_f1(yt, np.where(use_early, ss, ds)),
                 "early_fraction": float(np.mean(use_early))},
        "limitations": "Routing here is confidence-only; latency estimates require separate calibration."
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
