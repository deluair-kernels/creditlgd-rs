#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.(prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md|status)|.*\.DONE|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$'; then
  exit 1
fi
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
clang -O3 -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv}" uv run --python ">=3.11" --no-project --with scipy python benchmarks/check.py
