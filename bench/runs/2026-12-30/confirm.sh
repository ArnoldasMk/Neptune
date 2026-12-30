cd /home/armol/projektai/Neptune; export WAIT=5
bench/preload.sh > /dev/null
for i in 1 2 3 4 5; do
  T=16 UB=256 bench/run.sh confirm-base-$i gen 3 . --
  T=16 UB=256 bench/run.sh confirm-base-$i-4k 4k 1 . --
  T=12 UB=1024 LM=none bench/run.sh confirm-best-$i gen,4k 3 wt/next LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -- --moe-cache-mib 1800 --moe-cache-cpu-share 0.75
done
echo ALLDONE
