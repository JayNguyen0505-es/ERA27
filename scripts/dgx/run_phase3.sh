#!/usr/bin/env bash
# Phase 3 on the DGX (CPU analysis): waits for phase 2, then for every model x region runs
# transfer calibration (N=0), few-shot (N=30/50/100), local-data curves with all methods (incl. cond_*),
# online recalibration, and the fine-tune vs recalibration comparison. Memory-capped scopes via guard.sh.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
G() { local name="$1"; shift; MIN_FREE_GB=20 bash scripts/dgx/guard.sh "$name" systemd-run --user --scope -q -p MemoryMax=16G "$@"; }
until grep -q PHASE2_DONE logs/phase2.log 2>/dev/null; do sleep 300; done
MAG=magnitude/outputs/magnitude; TAB=magnitude/outputs/tables; OUT=magnitude/outputs/phase3
for m in AQ2009GM_gauss InstanceGM_gauss; do
  src=$MAG/$m/dev_predictions.csv
  G "p3_${m}_indomain" python magnitude/calibration_study.py --cal "$src" --test "$MAG/$m/test_predictions.csv" --out "$OUT/$m/indomain"
  for f in $TAB/$m/*_dl.csv; do
    r=$(basename "$f" _dl.csv)
    [ -f "$OUT/$m/$r/transfer/summary.csv" ] || G "p3_${m}_${r}_transfer" python magnitude/calibration_study.py --cal "$src" --test "$f" --out "$OUT/$m/$r/transfer"
    for n in 30 50 100; do
      [ -f "$OUT/$m/$r/fewshot$n/summary.csv" ] || G "p3_${m}_${r}_fs$n" python magnitude/calibration_study.py --cal "$src" --test "$f" \
        --few-shot $n --target-only --out "$OUT/$m/$r/fewshot$n"
    done
    [ -f "$OUT/$m/$r/curve/curve.csv" ] || G "p3_${m}_${r}_curve" python magnitude/local_data_curve.py --source "$src" --target "$f" \
      --estimator dl --workers 4 --out "$OUT/$m/$r/curve"
    [ -f "$OUT/$m/$r/online/summary.csv" ] || G "p3_${m}_${r}_online" python magnitude/online_study.py --source "$src" --target "$f" \
      --out "$OUT/$m/$r/online"
    ml=$TAB/$m/${r}_ml.csv
    [ "$m" = AQ2009GM_gauss ] && [ -f "$ml" ] && { [ -f "$OUT/ml/$r/temporal/summary.csv" ] || G "p3_ml_${r}" python magnitude/calibration_study.py \
      --cal "$ml" --temporal-split 0.5 --station-terms --out "$OUT/ml/$r/temporal"; }
  done
done
for d in magnitude/outputs/finetune/AQ2009GM_gauss/*/n*; do
  [ -f "$d/station_magnitudes.csv" ] || continue
  r=$(basename "$(dirname "$d")"); n=$(basename "$d")
  types=ML; [ "$r" = kawerau_2023 ] && types=MLv
  python magnitude/prep_tables.py --src "$d" --out-prefix "$OUT/finetune_tables/$r/$n" --mag-types $types
  [ -f "$OUT/finetune_tables/$r/${n}_dl.csv" ] && G "p3_ft_${r}_$n" python magnitude/calibration_study.py \
    --cal "$MAG/AQ2009GM_gauss/dev_predictions.csv" --test "$OUT/finetune_tables/$r/${n}_dl.csv" --out "$OUT/AQ2009GM_gauss/$r/finetune_$n"
done
python - <<'PY'
import glob, pandas as pd
rows = []
for f in sorted(glob.glob("magnitude/outputs/phase3/**/summary_by_k.csv", recursive=True)):
    t = pd.read_csv(f); t.insert(0, "study", f.split("phase3/")[1].rsplit("/", 1)[0]); rows.append(t)
if rows:
    pd.concat(rows).to_csv("magnitude/outputs/phase3/ALL_BY_K.csv", index=False)
print("PHASE3_DONE")
PY
