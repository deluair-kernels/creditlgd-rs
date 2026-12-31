#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.(prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md|status)|.*\.DONE|.*\.(log|dta)|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$'; then
  exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-O3 -mcpu=native -ffp-contract=off"
if [[ "$(uname -m)" == x86_64 ]]; then
  export CFLAGS="-O3 -march=native -ffp-contract=off"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
clang $CFLAGS -Wall -Wextra -Werror benchmarks/reference.c -o target/reference -lm
"$python_bin" benchmarks/check.py "$@"
