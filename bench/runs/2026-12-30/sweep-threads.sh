cd /home/armol/projektai/Neptune
for t in 8 24 32; do NC=0,2 T=$t bench/run.sh thr-02-$t gen 3 . --; done
for t in 16 24 31; do NC=0,1,2,3 T=$t bench/run.sh thr-all-$t gen 3 . --; done
NC=0,2 T=16 bench/run.sh thr-02-16 gen 3 . --
