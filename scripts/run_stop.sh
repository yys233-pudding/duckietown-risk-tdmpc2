#!/usr/bin/env bash
# Separate every three-episode packet into a fresh simulator process.
set -eu
out=${STOP_OUT:-runs/stop/eval}
mode=${STOP_MODE:-route}
workers=${STOP_WORKERS:-8}
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid worker count" >&2; exit 2; }
mkdir -p "$out"
logs=$(mktemp -d "$out/logs-XXXXXX")
echo "$logs"
status=0
pids=()
for packet in ${STOP_PACKETS:-701 1901 2601 5701 6701}; do
 for seed in ${BPLUS_SEEDS:-31 67 103}; do
  for map in ${BPLUS_MAPS:-Montreal_loop ETH_large_loop small_loop Caltech_loop01 udem1_empty 4way}; do
    key=${map}_${seed}_${packet}
    if [[ -s "$out/$mode/$seed/$map/$packet.json" ]]; then
      if [[ ${STOP_RESUME:-0} != 1 ]]; then
        echo "Existing packet $key. Set STOP_RESUME=1 only for identical runs." >&2
        status=1
      fi
      continue
    fi
    while [[ $(jobs -pr | wc -l) -ge "$workers" ]]; do sleep 4; done
    echo "$(date +%T) $mode $key"
    BPLUS_MAPS="$map" BPLUS_SEEDS="$seed" bash scripts/run_bplus.sh "$mode" --out "$out" --packets "$packet" > "$logs/$key.path" 2>&1 &
    pids+=("$!")
  done
 done
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
