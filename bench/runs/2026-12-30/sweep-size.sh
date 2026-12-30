cd /home/armol/projektai/Neptune; export NC=0,2 T=16 LM=none
bench/run.sh size-next-1536-s0 gen,4k 3 wt/next -- --moe-cache-mib 1536
for m in 1024 2048 2400; do bench/run.sh size-next-$m-s0 gen 3 wt/next -- --moe-cache-mib $m; done
for u in 512 1024; do UB=$u bench/run.sh ub-next-$u gen,4k 3 wt/next -- --moe-cache-mib 1024; done
echo ALLDONE
