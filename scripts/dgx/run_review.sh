#!/usr/bin/env bash
# Experiments added after the report review: bias diagnosis, then extra fine-tuning seeds in three light streams.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
G() { local n="$1" m="$2"; shift 2; THREADS=2 bash scripts/dgx/guard.sh "$n" systemd-run --user --scope -q -p MemoryMax="$m" "$@"; }
MAG=magnitude/outputs/magnitude
[ -f magnitude/outputs/review/bias/cross_summary.csv ] || G rv_bias 28G python magnitude/bias_diagnosis.py \
  --aq-model $MAG/AQ2009GM_gauss/model.pt --inst-model $MAG/InstanceGM_gauss/model.pt --run data/e2e/central_italy --out magnitude/outputs/review/bias
stream() {
  for r in "$@"; do for s in 1 2; do for n in 30 100; do
    o=magnitude/outputs/review/finetune/$r/n${n}_s$s
    [ -f "$o/station_magnitudes.csv" ] || G "rv_ft_${r}_n${n}_s$s" 12G python magnitude/finetune_magnitude.py --run "data/e2e/$r" \
      --checkpoint $MAG/AQ2009GM_gauss/model.pt --n $n --freeze all-but-head --max-epochs 10 --device cuda --batch-size 32 --workers 2 --seed $s --out "$o"
  done; done; done
}
stream calipatria_2021 & stream ridgecrest marradi_2023 & stream central_italy kawerau_2023 marche_2022 & wait
echo REVIEW_DONE
