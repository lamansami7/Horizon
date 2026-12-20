#!/bin/bash
# Save the current engine files as the A/B baseline (development only, ignored).
set -e
cd "$(dirname "$0")/.."
mkdir -p .anchors/hs-baseline
cp src/lib/hs/board.ts src/lib/hs/eval.ts src/lib/hs/search.ts .anchors/hs-baseline/
echo "Saved baseline in .anchors/hs-baseline/"
