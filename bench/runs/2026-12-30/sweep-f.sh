cd /home/armol/projektai/Neptune; export NC=0,2 LM=none
F="LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42"
for s in 0.6 0.75 0.9; do T=16 bench/run.sh fu-2300-s$s gen 3 wt/next $F -- --moe-cache-mib 2300 --moe-cache-cpu-share $s; done
for t in 12 14 20; do T=$t bench/run.sh fu-2300-s0.75-t$t gen 3 wt/next $F -- --moe-cache-mib 2300 --moe-cache-cpu-share 0.75; done
echo ALLDONE
