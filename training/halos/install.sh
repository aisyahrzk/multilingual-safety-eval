#!/usr/bin/env bash
# Clone HALOs, install it (its pinned versions matter), and register the mlsafe dataset adapters.
# Usage: training/halos/install.sh [HALOS_DIR]
set -euo pipefail
HALOS_DIR=${1:-$HOME/HALOs}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -d "$HALOS_DIR" ]; then git clone https://github.com/ContextualAI/HALOs "$HALOS_DIR"; fi
cp "$HERE/mlsafe_data.py" "$HALOS_DIR/train/mlsafe_data.py"
grep -q "mlsafe_data" "$HALOS_DIR/train/data.py" || printf '\n# mlsafe adapters\nfrom .mlsafe_data import *  # noqa\n' >> "$HALOS_DIR/train/data.py"
cp "$HERE/model_qwen3.yaml" "$HALOS_DIR/config/model/qwen3.yaml"
cp "$HERE/model_llama3.yaml" "$HALOS_DIR/config/model/llama3.yaml"
echo "HALOs at $HALOS_DIR; now run:  cd $HALOS_DIR && . install.sh   (creates the 'halos' conda env)"
echo "then:  pip install -e <this repo>   inside the halos env so mlsafe / mlsafe-train are available"
