cd /home/armol/projektai/Neptune; export NC=0,2 T=16 LM=none
UB=512  bench/run.sh ub512  4k 3 wt/next -- --moe-cache-mib 1024
UB=1024 bench/run.sh ub1024 4k 3 wt/next -- --moe-cache-mib 1024
UB=1024 bench/run.sh ub1024-12k 12k 3 wt/next -- --moe-cache-mib 1024
echo ALLDONE
