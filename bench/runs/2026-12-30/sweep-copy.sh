cd /home/armol/projektai/Neptune; export NC=0,2 T=16 LM=none
for s in 0.5 0.75; do bench/run.sh copy-1536-s$s gen 3 wt/next LLAMA_MOE_CACHE_CPU_COPY=1 -- --moe-cache-mib 1536 --moe-cache-cpu-share $s -lv 4; done
echo ALLDONE
