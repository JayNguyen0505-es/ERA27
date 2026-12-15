#!/usr/bin/env bash
# Phase 2 on the DGX: fetch the new public regions, station magnitude tables for both models, few-shot fine-tuning.
# Every step runs through guard.sh inside a systemd user scope with a hard memory cap (MEM_CAP, default 24G).
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
MEM_CAP="${MEM_CAP:-24G}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
G() { local name="$1"; shift; bash scripts/dgx/guard.sh "$name" systemd-run --user --scope -q -p MemoryMax="$MEM_CAP" "$@"; }
MAG=magnitude/outputs/magnitude
NEW="marradi_2023 calipatria_2021 kawerau_2023"
ALL="central_italy central_italy_hn ridgecrest marche_2022 $NEW"
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"

for r in $NEW; do
  [ -d "data/e2e/$r/waveforms" ] || G "fetch_$r" python magnitude/e2e_fetch.py --region "$r"
done

for m in AQ2009GM_gauss InstanceGM_gauss; do
  for r in $ALL; do
    [ "$m" = InstanceGM_gauss ] && case "$r" in central_italy*) continue ;; esac
    [ -d "data/e2e/$r" ] || continue
    o=magnitude/outputs/station/$m/$r
    [ -f "$o/station_magnitudes.csv" ] || G "st_${m}_$r" python magnitude/e2e_magnitudes.py --run "data/e2e/$r" \
      --magnitude-model "$MAG/$m/model.pt" --loc-source ref --p-source analyst --workers 4 --device cpu --out "$o"
    types=ML; [ "$r" = kawerau_2023 ] && types=MLv
    python magnitude/prep_tables.py --src "$o" --out-prefix "magnitude/outputs/tables/$m/$r" --mag-types $types
  done
done

for r in central_italy ridgecrest marche_2022 $NEW; do
  for n in 30 100; do
    o=magnitude/outputs/finetune/AQ2009GM_gauss/$r/n$n
    [ -f "$o/station_magnitudes.csv" ] || MEM_CAP=32G G "ft_${r}_n$n" python magnitude/finetune_magnitude.py --run "data/e2e/$r" \
      --checkpoint "$MAG/AQ2009GM_gauss/model.pt" --n $n --freeze all-but-head --max-epochs 10 --device cuda \
      --batch-size 32 --workers 2 --out "$o"
  done
done
echo PHASE2_DONE
