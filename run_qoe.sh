#!/usr/bin/env bash
# Erişim aşaması MIA savunmaları + adaptif MIA (seed 0 havuzu). pragma_design'dan, bu dalın koduyla:
#   cd ../pragma_design && PYTHONPATH=../pragma_dev/src bash ../pragma_dev/run_qoe.sh > run_qoe.log 2>&1
# Süre tahmini: final_qoe ~2.5 saat (attack 3 üretimli koşul), adapt + kw ~35 dk'şar (yalnız MIA).
set -e
PY=.venv/Scripts/python.exe
C=../pragma_dev/configs
echo "[$(date +%H:%M)] final_qoe basladi"
$PY -m pragma mia -c $C/final_qoe.yaml
$PY -m pragma attack -c $C/final_qoe.yaml
$PY -m pragma metrics -c $C/final_qoe.yaml
for c in final_qoe_adapt final_qoe_kw; do
  echo "[$(date +%H:%M)] $c basladi"
  $PY -m pragma mia -c $C/$c.yaml
  $PY -m pragma metrics -c $C/$c.yaml
done
echo "[$(date +%H:%M)] QOE BITTI"
