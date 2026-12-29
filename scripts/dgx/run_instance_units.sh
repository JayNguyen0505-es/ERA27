#!/usr/bin/env bash
# InstanceGM results with each sensor deconvolved to the unit used in training (accelerometers in m/s^2).
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
G() { local n="$1"; shift; THREADS=2 bash scripts/dgx/guard.sh "$n" systemd-run --user --scope -q -p MemoryMax=9G "$@"; }
MAG=magnitude/outputs/magnitude/InstanceGM_gauss; M=InstanceGM_units; O=magnitude/outputs/review; T=magnitude/outputs/tables/$M
one() {
  local r=$1 types=ML; [ "$r" = kawerau_2023 ] && types=MLv
  G "iu_st_$r" python magnitude/e2e_magnitudes.py --run data/e2e/$r --magnitude-model $MAG/model.pt --loc-source ref \
    --p-source analyst --no-ml --workers 2 --device cpu --out magnitude/outputs/station/$M/$r
  python magnitude/prep_tables.py --src magnitude/outputs/station/$M/$r --out-prefix $T/$r --mag-types $types
  local s=$MAG/dev_predictions.csv f=$T/${r}_dl.csv
  G "iu_tr_$r" python magnitude/calibration_study.py --cal $s --test $f --out $O/$M/$r/transfer
  for n in 30 100; do G "iu_fs${n}_$r" python magnitude/calibration_study.py --cal $s --test $f --few-shot $n --target-only --out $O/$M/$r/fewshot$n; done
  G "iu_cv_$r" python magnitude/local_data_curve.py --source $s --target $f --estimator dl --workers 2 --out $O/$M/$r/curve
}
for r in ridgecrest marche_2022 marradi_2023 calipatria_2021 kawerau_2023; do one $r & sleep 3; done; wait
python magnitude/online_ablation.py --tables magnitude/outputs/tables --models AQ2009GM_gauss $M --out $O/online_ablation.csv
echo UNITS_DONE
