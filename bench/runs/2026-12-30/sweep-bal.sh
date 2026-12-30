cd /home/armol/projektai/Neptune; export NC=0,2 LM=none T=12 UB=1024 WAIT=5
F="LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42"
bench/run.sh bal-s0.75-off gen 3 wt/next $F GGML_VK_DISABLE_SLOT_SKIP=1 -- --moe-cache-mib 1800 --moe-cache-cpu-share 0.75
bench/run.sh bal-s0.6-on gen 3 wt/next $F -- --moe-cache-mib 1800 --moe-cache-cpu-share 0.6
bench/run.sh bal-s0.6-off gen 3 wt/next $F GGML_VK_DISABLE_SLOT_SKIP=1 -- --moe-cache-mib 1800 --moe-cache-cpu-share 0.6
echo ALLDONE
