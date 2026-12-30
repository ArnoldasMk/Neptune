cd /home/armol/projektai/Neptune; export NC=0,2 LM=none T=12
F="LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42"
bench/run.sh skip-off-1 gen 3 wt/next $F GGML_VK_DISABLE_SLOT_SKIP=1 -- --moe-cache-mib 2300 --moe-cache-cpu-share 0.75
bench/run.sh skip-on-1 gen 3 wt/next $F -- --moe-cache-mib 2300 --moe-cache-cpu-share 0.75
bench/run.sh skip-off-2 gen 3 wt/next $F GGML_VK_DISABLE_SLOT_SKIP=1 -- --moe-cache-mib 2300 --moe-cache-cpu-share 0.75
bench/run.sh skip-on-2 gen 3 wt/next $F -- --moe-cache-mib 2300 --moe-cache-cpu-share 0.75
echo ALLDONE
