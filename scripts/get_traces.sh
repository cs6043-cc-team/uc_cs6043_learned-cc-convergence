#!/usr/bin/env bash
# Download the Mahimahi LTE downlink traces used in E2 (GPL-3.0, see NOTICE).
set -euo pipefail
cd "$(dirname "$0")/../traces"
BASE=https://raw.githubusercontent.com/ravinet/mahimahi/master/traces
for t in Verizon-LTE-driving ATT-LTE-driving TMobile-LTE-driving; do
  if [ ! -s "$t.down" ]; then
    echo "downloading $t.down"
    curl -fsSL -o "$t.down" "$BASE/$t.down"
  fi
done
ls -l *.down
