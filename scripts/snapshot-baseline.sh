#!/bin/bash
# Save the current engine files as the A/B baseline (development only, ignored).
set -e
cd "$(dirname "$0")/.."
mkdir -p .anchors/hs-baseline
rm -f .anchors/hs-baseline/*.ts
cp src/lib/hs/*.ts .anchors/hs-baseline/
rm -f .anchors/hs-baseline/hs.test.ts .anchors/hs-baseline/worker.ts
echo "Saved baseline in .anchors/hs-baseline/"
