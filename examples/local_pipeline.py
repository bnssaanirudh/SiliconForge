"""No-key SDK integration: generate a synthetic window, evaluate and emit JSON."""
import argparse,json,math
from dataclasses import asdict
from siliconforge import Runtime,Policy
p=argparse.ArgumentParser();p.add_argument("binary");p.add_argument("model");args=p.parse_args()
r=Runtime(args.binary,args.model)
window=[.1*math.sin(i/10) for i in range(1152)]
print(json.dumps({"source":"synthetic","result":asdict(r.predict(window,"full")),
                  "budget_zero":asdict(r.predict(window,"auto",Policy(budget_ms=0)))},allow_nan=False))
