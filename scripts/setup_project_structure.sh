#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

dirs=(
  config
  data/raw data/processed data/external data/embeddings data/images
  notebooks
  src/preprocessing src/models src/retrieval src/inference src/utils src/api
  models/checkpoints models/pretrained models/exported
  tests
  scripts
  logs
  outputs/predictions outputs/reports outputs/figures
  docs
)

for dir in "${dirs[@]}"; do
  mkdir -p "$dir"
done

printf 'Created project folders under %s\n' "$ROOT_DIR"