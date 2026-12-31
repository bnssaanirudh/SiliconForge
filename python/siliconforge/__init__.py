"""Small dependency-free local subprocess SDK. No network service or model import."""
from dataclasses import dataclass, asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import subprocess

class NativeError(RuntimeError):
    """The local runtime rejected a request or couldn't run."""

@dataclass(frozen=True)
class Policy:
    threshold: float = .85
    budget_ms: float = 3
    shallow_ms: float = 1
    full_ms: float = 3

    def __post_init__(self):
        if not all(math.isfinite(x) for x in asdict(self).values()):
            raise ValueError("Nonfinite policy")
        if not 0 <= self.threshold <= 1 or not 0 <= self.budget_ms <= 10000 or not 0 < self.shallow_ms <= self.full_ms <= 10000:
            raise ValueError("Policy out of bounds")

    def json(self):
        return json.dumps({"schema": 1, "cost_source": "illustrative_estimates", **asdict(self)}, allow_nan=False)

@dataclass(frozen=True)
class Prediction:
    route: str
    label: int | None
    confidence: float | None
    logits: tuple[float, ...]

class Runtime:
    def __init__(self, executable, model, timeout=10):
        self.executable = Path(executable).resolve()
        self.model = Path(model).resolve()
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError("Timeout must be within (0,120] seconds")
        self.timeout = timeout
        version = self._call("--version")
        if not version["version"].startswith("0.9.") or version["graph"] != "SFGRAPH1/SFBIN1":
            raise NativeError("Unsupported native version")
        self.version = version
        self.model_info = self.inspect()

    def _call(self, *args):
        try:
            r = subprocess.run([str(self.executable), *map(str, args)], capture_output=True, text=True,
                               timeout=self.timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise NativeError("Native execution failed or timed out") from exc
        if r.returncode:
            raise NativeError(f"Native exit {r.returncode}: {r.stderr.strip()[:512]}")
        try:
            return json.loads(r.stdout, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        except ValueError as exc:
            raise NativeError("Invalid native JSON") from exc

    def inspect(self):
        return self._call("inspect", self.model)

    def validate(self, window):
        return self._call("validate", self.model, Path(window).resolve())["valid"]

    def inspect_profile(self, profile):
        return self._call("policy-inspect", self.model, Path(profile).resolve())

    def predict(self, window, mode="full", policy=None):
        if mode not in ("shallow", "full", "auto") or (mode != "auto" and policy is not None):
            raise ValueError("Invalid prediction mode or policy")
        def invoke(path):
            args = [self.model, path, mode]
            if mode == "auto":
                p = policy or Policy()
                args.extend([p.threshold, p.budget_ms, p.shallow_ms, p.full_ms])
            result = self._call(*args)
            return Prediction(result["route"], result["label"], result["confidence"], tuple(result["logits"]))
        if isinstance(window, (str, Path)):
            return invoke(Path(window).resolve())
        values = tuple(window)
        if len(values) != 1152 or any(not math.isfinite(v) for v in values):
            raise ValueError("Expected 1,152 finite channel-major numbers")
        with TemporaryDirectory(prefix="siliconforge-") as temp:
            path = Path(temp) / "window.txt"
            path.write_text(" ".join(format(v, ".17g") for v in values), encoding="ascii")
            return invoke(path)

    def batch(self, windows, mode="full", policy=None):
        """Ordered bounded convenience loop; not the optimized in-process batch API."""
        result = []
        for i, window in enumerate(windows):
            if i >= 512:
                raise ValueError("Batch limit is 512 windows")
            result.append(self.predict(window, mode, policy))
        return result
