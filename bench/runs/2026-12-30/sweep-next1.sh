cd /home/armol/projektai/Neptune; export NC=0,2 T=16 LM=none
for s in 0 0.25 0.5 0.75; do bench/run.sh next-1536-s$s gen 3 wt/next -- --moe-cache-mib 1536 --moe-cache-cpu-share $s; done
for m in 1024 2048 2400; do bench/run.sh next-$m-s0 gen 3 wt/next -- --moe-cache-mib $m; done
bench/run.sh next-1536-s0-4k 4k 3 wt/next -- --moe-cache-mib 1536
echo ALLDONE
