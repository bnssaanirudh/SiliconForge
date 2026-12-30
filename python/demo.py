"""Generate deterministic synthetic untrained graph/window and exercise native routes."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from graph import export, fixture

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output", type=Path, default=Path("runs/synthetic"))
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
model, x = fixture(2026)
export(args.output / "fixture.sf", model)
np.savetxt(args.output / "window.txt", x, fmt="%.9g")
binary = Path(__file__).resolve().parents[1] / "build" / "siliconforge"
for options in (["full"], ["auto", "0", "1", "1", "2"],
                ["auto", "1", "2", "1", "2"], ["auto", "1", "1", "1", "2"]):
    response = subprocess.check_output([binary, args.output/"fixture.sf", args.output/"window.txt", *options], text=True)
    print(json.dumps({"synthetic_untrained": True, "illustrative_budget_estimates": True,
                      "options": options, "result": json.loads(response)}))
