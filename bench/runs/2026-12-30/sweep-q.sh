cd /home/armol/projektai/Neptune; export NC=0,2 T=16 LM=none
bench/run.sh q-2300-s0.6-copy gen 3 wt/next LLAMA_MOE_CACHE_CPU_COPY=1 -- --moe-cache-mib 2300 --moe-cache-cpu-share 0.6
bench/run.sh q-2300-s0.6-copy-bs gen 3 wt/next LLAMA_MOE_CACHE_CPU_COPY=1 -- --moe-cache-mib 2200 --moe-cache-cpu-share 0.6 -bs
echo ALLDONE
