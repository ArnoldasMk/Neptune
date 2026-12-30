cd /home/armol/projektai/Neptune; export NC=0,2 LM=none T=12 UB=1024 WAIT=5
F="LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42"
for i in 1 2; do for t in next tv; do bench/run.sh tv-$t-$i 4k 3 wt/$t $F -- --moe-cache-mib 1800 --moe-cache-cpu-share 0.75; done; done
echo ALLDONE
