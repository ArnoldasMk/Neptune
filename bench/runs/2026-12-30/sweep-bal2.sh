cd /home/armol/projektai/Neptune
for r in 1 2; do for c in "12 0.85" "16 0.85" "14 0.85" "10 0.85" "12 0.8" "12 0.9" "16 0.9"; do set -- $c
echo "r$r T=$1 share=$2 $(T=$1 SHARE=$2 MIB=1000 bench/tl.sh sw2 wt/c128-bin LLAMA_MOE_CACHE_BORROW=2,1580 2>&1 | sed 's/sclk.*sha/sha/;s/wait_cpu.*between/between/')"; done; done; echo ALLDONE
