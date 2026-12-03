#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
PY=/Users/christopherhay/chris-source/qlm/.venv/bin/python
for cfg in "10000:svd-32" "100000:svd-64"; do
  n=${cfg%%:*}; e=${cfg#*:}; tag=$n
  $PY -E -P -u v6/t3lite.py data-ts $n --embed data-ts/embed-$n-$e.npz --cycles 5 --alternating --confirm > docs/tables/t3lite-alt-$tag.txt 2>&1 &
  $PY -E -P -u v6/t3lite.py data-ts $n --embed data-ts/embed-$n-$e.npz --cycles 5 --confirm --out runs/t3lite/t3-$tag.json > docs/tables/t3lite-$tag.txt 2>&1
  for s in 1 2 3 4 5; do
    $PY -E -P -u v6/t3lite.py data-ts $n --embed data-ts/embed-$n-$e.npz --cycles 5 --random $s --accept runs/t3lite/t3-$tag.acc.json --confirm > docs/tables/t3lite-rand$s-$tag.txt 2>&1 &
  done
  wait
done
echo ALL DONE
