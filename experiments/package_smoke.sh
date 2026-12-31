#!/bin/sh
set -eu
root=$(pwd)
mkdir -p runs/extensions/wheel
python -m pip wheel --no-build-isolation --no-deps --no-index --wheel-dir "$root/runs/extensions/wheel" ./python
python -m venv "$root/runs/extensions/venv"
wheel=$(find "$root/runs/extensions/wheel" -maxdepth 1 -name '*.whl' -print -quit)
"$root/runs/extensions/venv/bin/python" -m pip install --no-index --no-deps "$wheel"
"$root/runs/extensions/venv/bin/python" examples/local_pipeline.py "$root/build/siliconforge" "$root/web/assets/har.sf" > runs/extensions/wheel-smoke.json
sha256sum "$wheel" > runs/extensions/wheel-sha256.txt
