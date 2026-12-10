#!/usr/bin/env bash
# 3 seed tekrarı: her ek havuz için havuz + indeks + saldırı + MIA + metrik + grafik. GPU kullanır (~2 saat/havuz).
# Çalıştır: bash run_seeds.sh > run_seeds.log 2>&1
set -e
PY=.venv/Scripts/python.exe
for k in 1 2; do
  c=configs/final_s$k.yaml
  echo "[$(date +%H:%M)] havuz $k basladi"
  $PY -m pragma build-data -c $c
  $PY -m pragma build-index -c $c
  $PY -m pragma attack -c $c
  $PY -m pragma mia -c $c
  $PY -m pragma metrics -c $c
  $PY -m pragma plot -c $c || true
  echo "[$(date +%H:%M)] havuz $k bitti"
done
echo "[$(date +%H:%M)] SEEDLER BITTI"
