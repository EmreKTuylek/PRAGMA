#!/usr/bin/env bash
# Erişim aşaması MIA savunmaları + adaptif MIA (seed 0 havuzu). pragma_design'dan, bu dalın koduyla:
#   cd ../pragma_design && PYTHONPATH=../pragma_dev/src bash ../pragma_dev/run_qoe.sh > run_qoe.log 2>&1
# Önem sırası: önce MIA (naif, kelime silme, anahtar kelime; ~25-35 dk'şar), en son hedefli attack (~2.5 saat).
set -e
PY=.venv/Scripts/python.exe
C=../pragma_dev/configs
for c in final_qoe final_qoe_adapt final_qoe_kw; do
  echo "[$(date +%H:%M)] $c mia basladi"
  $PY -m pragma mia -c $C/$c.yaml
  $PY -m pragma metrics -c $C/$c.yaml
done
echo "[$(date +%H:%M)] final_qoe attack basladi"
$PY -m pragma attack -c $C/final_qoe.yaml
$PY -m pragma metrics -c $C/final_qoe.yaml
echo "[$(date +%H:%M)] QOE BITTI"
