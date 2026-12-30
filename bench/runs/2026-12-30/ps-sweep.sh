cd /home/armol/projektai/Neptune
one(){ n=$1; pre=$2; shift 2; rm -f logs/ps-s.log; bench/gpurun.sh 240 ps-s $pre python3 bench/strata.py 131072 1000 60 160 "$@" --kv q8_0 --vram-reserve-mib 256 --no-draft --lookup 0 --window 1 > /dev/null 2>&1; echo "$n | $(grep -oE 'last half +[0-9.]+' logs/ps-s.log | grep -oE '[0-9.]+' | tr '\n' ' ') | $(grep -oE '[0-9]+ of 14336' logs/strata-engine.log | head -1) | $(grep '### exit' logs/ps-s.log | cut -c5-11)"; }
B="numactl --cpunodebind=0,2 --interleave=0,2"
one t16 "$B" --threads 16 --any-node
one t12 "$B" --threads 12 --any-node
one t24 "$B" --threads 24 --any-node
one t16route "$B" STRATA_NEMO_ROUTE_GPU=1 --threads 16 --any-node
one t16pin "$B" --threads 16 --any-node --pin-workers auto
one t32all "numactl --interleave=0,2" --threads 32 --any-node
one t16swap0 "$B" --threads 16 --any-node --expert-swaps 0
echo SWEPT
