cd /home/armol/projektai/Neptune
run(){ n=$1; shift; for w in $(seq 30); do pgrep -x strata-poly > /dev/null || break; sleep 2; done; rm -f logs/$n.log logs/$n.temps; TAG=$n bench/gpurun.sh 2400 $n numactl --cpunodebind=0,2 --interleave=0,2 python3 bench/strata.py 131072 120000 2048 96 STRATA_PF_I8MMA=1 STRATA_NEMO_ROUTE_GPU=1 "$@" --prompt-batch 2048 --threads 24 --kv q8_0 --kv-whole --any-node --vram-reserve-mib 256 --no-draft --lookup 0 --window 1 > /dev/null 2>&1; cp logs/strata-answers.json logs/$n.answers.json; echo "== $n"; grep -vE '^###|^cmd' logs/$n.log | cut -c1-150; }
run pv120-a STRATA_NEMO_STAGE_MB=1024 STRATA_NEMO_ROUTE_CHUNK=2048
run pv120-b STRATA_NEMO_STAGE_MB=512
echo DONE120
