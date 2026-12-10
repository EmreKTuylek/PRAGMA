#!/usr/bin/env bash
# Colab: anahtar kelime bütçesi taraması (14/10/6) x 3 havuz, none vs qoe_ms15. Sonuçlar doğrudan Drive'a.
# Kullanım: bash colab_tarama.sh /content/drive/MyDrive/pragma_colab_sonuc
OUT=${1:?çıktı dizini}
export PYTHONPATH=src
C=configs/final_qoe_kw_atk.yaml
for h in "final 13 0" "final_s1 14 1" "final_s2 15 2"; do
  set -- $h; pool=$1
  for k in 14 10 6; do
    run=kw${k}_${pool}
    [ -f "$OUT/$run/metrics.csv" ] && { echo "atla $run"; continue; }   # kopma sonrası kaldığı yerden
    S="--set data.out_dir=data/$pool --set data.seed=$2 --set data.split_seed=$3 --set index.dir=data/$pool/index --set run_name=$run --set output.dir=$OUT --set attack.keywords=$k"
    echo "=== $(date +%H:%M) $run"
    python -m pragma attack -c $C $S 2>&1 | grep -E "sorgu|Error|error"
    python -m pragma metrics -c $C $S > /dev/null 2>&1
  done
done
echo "=== $(date +%H:%M) bitti"
