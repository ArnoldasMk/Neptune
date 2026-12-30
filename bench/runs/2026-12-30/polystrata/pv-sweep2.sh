cd /home/armol/projektai/Neptune
one(){ n="$1"; shift; for w in $(seq 20); do pgrep -x strata-poly > /dev/null || break; sleep 2; done; rm -f logs/pv.log; bench/gpurun.sh 300 pv numactl --cpunodebind=0,2 --interleave=0,2 python3 bench/strata.py 131072 4096 4096 96 STRATA_PF_I8MMA=1 STRATA_NEMO_ROUTE_GPU=1 "$@" --kv q8_0 --kv-whole --any-node --vram-reserve-mib 256 --no-draft --lookup 0 --window 1 > /dev/null 2>&1
echo "$n | fill $(grep fill logs/pv.log | grep -oE '[0-9.]+ tok/s' | head -1) | prompt $(grep prompt logs/pv.log | grep -oE 'prompt +[0-9.]+' | grep -oE '[0-9.]+' | tr '\n' ' ')| gen $(grep -oE 'last half +[0-9.]+' logs/pv.log | grep -oE '[0-9.]+' | tr '\n' ' ')| pauses $(grep -c PAUSED logs/pv.temps) $(grep -E 'ERR|ended' logs/pv.log | head -1 | cut -c1-100) $(grep -oE '[0-9]+ of 14336' logs/strata-engine.log | head -1)"; }
one "stage 64   batch 2048 t24" STRATA_NEMO_STAGE_MB=64 --prompt-batch 2048 --threads 24
one "stage 512  batch 2048 t24" STRATA_NEMO_STAGE_MB=512 --prompt-batch 2048 --threads 24
one "stage 1024 batch 2048 t24" STRATA_NEMO_STAGE_MB=1024 --prompt-batch 2048 --threads 24
one "stage 1500 batch 2048 t24" STRATA_NEMO_STAGE_MB=1500 --prompt-batch 2048 --threads 24
one "stage 1024 batch 2048 t24 chunk2048" STRATA_NEMO_STAGE_MB=1024 STRATA_NEMO_ROUTE_CHUNK=2048 --prompt-batch 2048 --threads 24
one "stage 1024 batch 2048 t24 min1" STRATA_NEMO_STAGE_MB=1024 STRATA_NEMO_STREAM_MIN_USES=1 --prompt-batch 2048 --threads 24
one "default stage batch 2048 t24" --prompt-batch 2048 --threads 24
one "stage 1024 batch 1024 t24" STRATA_NEMO_STAGE_MB=1024 --prompt-batch 1024 --threads 24
echo SWEPT
