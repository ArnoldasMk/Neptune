cd /home/armol/projektai/Neptune; export NC=0,2 LM=none T=12 UB=1024 WAIT=5
F="LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42"
for i in 3 4; do for e in 0 1; do bench/run.sh ev$e-$i gen 3 wt/ev $F GGML_VK_HOST_CALL_EVENTS=$e -- --moe-cache-mib 1800 --moe-cache-cpu-share 0.75; done; done
echo ALLDONE
