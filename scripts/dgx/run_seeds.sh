#!/usr/bin/env bash
# Two more training seeds per magnitude model (same event split), one GPU training at a time, then station tables.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
G() { local n="$1" m="$2"; shift 2; bash scripts/dgx/guard.sh "$n" systemd-run --user --scope -q -p MemoryMax="$m" "$@"; }
MAG=magnitude/outputs/magnitude_seeds
tables() {
  local m=$1; shift
  for r in "$@"; do
    local o=magnitude/outputs/station/$m/$r types=ML; [ "$r" = kawerau_2023 ] && types=MLv
    [ -d "data/e2e/$r" ] || continue
    [ -f "$o/station_magnitudes.csv" ] || THREADS=2 G "sd_st_${m}_$r" 12G python magnitude/e2e_magnitudes.py --run data/e2e/$r \
      --magnitude-model $MAG/$m/model.pt --loc-source ref --p-source analyst --no-ml --workers 3 --device cpu --out "$o"
    python magnitude/prep_tables.py --src "$o" --out-prefix magnitude/outputs/tables/$m/$r --mag-types $types
  done
}
for s in 1 2; do
  for d in AQ2009GM InstanceGM; do
    m=${d}_s$s ep=40; [ $d = InstanceGM ] && ep=30
    for try in $(seq 1 60); do
      [ -f "$MAG/$m/test_predictions.csv" ] && break
      G "sd_train_${m}_try$try" 40G python magnitude/train_magnitude.py --dataset $d --epochs $ep --device cuda --workers 6 --loss gaussian --seed $s --split-seed 0 --out $MAG/$m
      [ -f "$MAG/$m/test_predictions.csv" ] || sleep 60
    done
    if [ $d = AQ2009GM ]; then tables $m central_italy central_italy_hn ridgecrest marche_2022 marradi_2023 calipatria_2021 kawerau_2023 &
    else tables $m ridgecrest marche_2022 marradi_2023 calipatria_2021 kawerau_2023 & fi
  done
done
wait
echo SEEDS_DONE
