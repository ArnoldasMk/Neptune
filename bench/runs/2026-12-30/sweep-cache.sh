cd /home/armol/projektai/Neptune; export NC=0,2 T=16
for s in 0 0.5 0.95; do bench/run.sh cache-main-mmap-s$s gen 3 . -- --moe-cache-mib 1536 --moe-cache-cpu-share $s; done
for s in 0 0.5 0.95; do LM=none bench/run.sh cache-main-none-s$s gen 3 . -- --moe-cache-mib 1536 --moe-cache-cpu-share $s; done
LM=none bench/run.sh cache-p2-none-s0 gen 3 wt/p2 -- --moe-cache-mib 1536 --moe-cache-cpu-share 0
for s in 0.5 0.8 0.95 1; do LM=none bench/run.sh cache-p2s-none-s$s gen 3 wt/p2s -- --moe-cache-mib 1536 --moe-cache-cpu-share $s; done
echo ALLDONE
