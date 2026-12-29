#!/usr/bin/env bash
# Three confirmation sequences, not used when the rolling and straight-line corrections were designed.
# Criterion fixed beforehand: straight line has lower MAE than the constant shift in >= 4 of 6 cases, mean coverage >= 0.93.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
G() { local n="$1"; shift; THREADS=2 bash scripts/dgx/guard.sh "$n" systemd-run --user --scope -q -p MemoryMax=10G "$@"; }
T=magnitude/outputs/tables_confirm
one() {
  local r=$1 types=ML; [ $r = taupo_2022 ] && types=MLv
  G cf_fetch_$r python magnitude/e2e_fetch.py --region $r
  for p in AQ2009GM_gauss:AQ2009GM_gauss InstanceGM_gauss:InstanceGM_units; do
    local m=${p%%:*} o=${p##*:}
    G cf_st_${o}_$r python magnitude/e2e_magnitudes.py --run data/e2e/$r --magnitude-model magnitude/outputs/magnitude/$m/model.pt \
      --loc-source ref --p-source analyst --workers 3 --device cpu --out magnitude/outputs/station/$o/$r
    python magnitude/prep_tables.py --src magnitude/outputs/station/$o/$r --out-prefix $T/$o/$r --mag-types $types
  done
}
for r in parma_2024 lamont_2024 taupo_2022; do one $r & sleep 5; done; wait
python magnitude/window_study.py --tables $T --out magnitude/outputs/review/confirm.csv
echo CONFIRM_DONE
