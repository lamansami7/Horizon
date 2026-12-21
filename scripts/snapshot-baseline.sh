#!/bin/bash
# Save the current engine files as the A/B baseline (development only, ignored).
set -e
cd "$(dirname "$0")/.."
mkdir -p .anchors/horizon-baseline
rm -f .anchors/horizon-baseline/*.ts
cp src/lib/horizon/*.ts .anchors/horizon-baseline/
rm -f .anchors/horizon-baseline/horizon.test.ts .anchors/horizon-baseline/worker.ts
echo "Saved baseline in .anchors/horizon-baseline/"
