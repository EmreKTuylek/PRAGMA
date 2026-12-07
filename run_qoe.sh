#!/usr/bin/env bash
# Sorgu örtüşme savunması + adaptif saldırgan (seed 0 havuzu). pragma_design'dan, bu dalın koduyla çalışır:
#   cd ../pragma_design && PYTHONPATH=../pragma_dev/src bash ../pragma_dev/run_qoe.sh > run_qoe.log 2>&1
set -e
PY=.venv/Scripts/python.exe
for c in final_qoe final_qoe_adapt; do
  echo "[$(date +%H:%M)] $c basladi"
  $PY -m pragma attack -c ../pragma_dev/configs/$c.yaml
  $PY -m pragma mia -c ../pragma_dev/configs/$c.yaml
  $PY -m pragma metrics -c ../pragma_dev/configs/$c.yaml
  echo "[$(date +%H:%M)] $c bitti"
done
echo "[$(date +%H:%M)] QOE BITTI"
