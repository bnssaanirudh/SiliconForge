#!/bin/sh
set -eu
out=${1:-build/experimental.wasm}
mkdir -p "$(dirname "$out")"
clang++ --target=wasm32 -std=c++17 -O2 -ffp-contract=off -fno-builtin -nostdlib -Wall -Wextra -Werror experiments/wasm/kernel.cpp -Wl,--no-entry -Wl,--export=sf_weights -Wl,--export=sf_input -Wl,--export=sf_logits -Wl,--export=sf_infer -Wl,--export-memory -Wl,--initial-memory=131072 -Wl,--max-memory=131072 -o "$out"
