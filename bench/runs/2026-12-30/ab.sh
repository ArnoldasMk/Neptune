cd /home/armol/projektai/Neptune   # usage: ab.sh <n> : alternating generation runs at 120K, early route off/on
for i in $(seq $1); do for e in 0 1; do rm -f logs/ab-er$e.log; TMO=600 bench/drun.sh ab-er$e wt/c128 --load next-120k --depths 120000 --runs 3 --tests gen LLAMA_NEMOCHONK_EARLY_ROUTE=$e -- ; grep -hE ' gen |exited|FAULT' logs/ab-er$e.log | sed "s/^/route=$e/"; done; done
